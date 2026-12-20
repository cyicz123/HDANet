"""Strict anti-leakage low-label / zero-label Protocol B DataModule for Route 2 (PB-Distill).

Guarantees:
1. Protocol B (``contiguous_guard``) only: >=76s temporal gap across train/val/test.
2. Exact 1-based zone mapping: visible camera slot ``i`` loads ``crop_video{visible_zones[i]}``
   and aligns with ``gt_counts[:, visible_zones[i] - 1]``. Blind camera videos are never loaded.
3. Hard zero-leakage label isolation:
   - When ``blind_label_frac < 1.0``, masked-out training blind labels (``mask == 0``) and ALL
     validation blind labels are never copied into dataset tensors (stored strictly as ``0.0`` via
     boolean row indexing — never ``0.0 * target``).
   - Total-scene count ``sum(S1..S5)`` is never exposed in training or validation batches.
4. Supports ``contiguous_survey`` (single contiguous block without crossing temporal gaps whenever
   possible) and ``stratified_uniform`` sampling with an isolated ``np.random.default_rng`` seed
   (never calls ``torch.seed()``).
5. OmegaConf containers (``ListConfig`` / ``DictConfig``) are recursively converted to native
   Python containers before ``save_hyperparameters`` for PyTorch 2.6+/2.10 ``weights_only=True``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as scio
import torch
from lightning import LightningDataModule
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    get_protocol_b_splits,
    load_split_indices,
    load_wifi_array,
    reconstruct_full_video,
)

VALID_SPLIT_PROTOCOLS: Tuple[str, ...] = ("contiguous_guard",)
VALID_BLIND_LABEL_FRACS: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.25, 1.0)
VALID_SAMPLING_MODES: Tuple[str, ...] = ("contiguous_survey", "stratified_uniform")
CANONICAL_BLIND_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 2), (4, 5), (2, 3))
DEFAULT_VISIBLE_ZONES: Dict[Tuple[int, int], List[int]] = {
    (1, 2): [3, 4, 5],
    (4, 5): [1, 2, 3],
    (2, 3): [1, 4, 5],
}


def to_native(obj: Any) -> Any:
    """Recursively convert OmegaConf / numpy containers and scalars into plain Python types."""
    if isinstance(obj, (DictConfig, ListConfig)):
        obj = OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, Mapping):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def load_raw_gt_counts(label_path: str) -> np.ndarray:
    """Load raw ``gt_counts`` matrix ``(T, >=6)`` WITHOUT pre-mask full-table Total assertion.

    Only checks 2D shape with at least 6 columns so split-and-mask-first callers can validate
    ``sum(S1..S5) == Total`` strictly on rows permitted to expose all 5 zones.
    """
    raw = scio.loadmat(label_path)["gt_counts"]
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Expected gt_counts with >= 6 columns, got shape {raw.shape}")
    return np.asarray(raw[:, :6], dtype=np.float64)


def _assert_gt_identity_on_rows(
    gt_6col: np.ndarray,
    rows_mask: Optional[np.ndarray],
    split_name: str,
) -> None:
    """Verify ``sum(S1..S5) == Total`` ONLY on rows allowed to expose all 5 zones."""
    sub = gt_6col if rows_mask is None else gt_6col[np.asarray(rows_mask, dtype=bool)]
    if len(sub) == 0:
        return
    zone_sum = np.sum(sub[:, :5], axis=1)
    total = sub[:, 5]
    if not np.allclose(zone_sum, total, atol=1e-4):
        raise AssertionError(
            f"GT invariant violated on exposed {split_name} rows: sum(gt_counts[:, :5]) != gt_counts[:, 5]"
        )


def validate_blind_label_frac(blind_label_frac: float) -> float:
    """Validate and return canonical float value for ``blind_label_frac``."""
    frac = float(blind_label_frac)
    for valid in VALID_BLIND_LABEL_FRACS:
        if math.isclose(frac, valid, rel_tol=0.0, abs_tol=1e-9):
            return valid
    raise ValueError(
        f"Invalid blind_label_frac={blind_label_frac!r}. "
        f"Expected one of {VALID_BLIND_LABEL_FRACS}."
    )


def resolve_zone_split(
    blind_pair: Sequence[int],
    visible_zones: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[int]]:
    """Validate and resolve 1-based ``(blind_pair, visible_zones)`` partition of zones ``1..5``."""
    bp_native = [int(z) for z in to_native(blind_pair)]
    if len(bp_native) != 2 or len(set(bp_native)) != 2:
        raise ValueError(f"blind_pair must contain 2 distinct zone IDs in 1..5, got {bp_native}.")
    if any(z < 1 or z > 5 for z in bp_native):
        raise ValueError(f"blind_pair zone IDs must be in 1..5, got {bp_native}.")
    bp_sorted = sorted(bp_native)
    bp_key = (bp_sorted[0], bp_sorted[1])

    if visible_zones is None:
        vis = list(DEFAULT_VISIBLE_ZONES.get(bp_key, [z for z in range(1, 6) if z not in bp_sorted]))
    else:
        vis = [int(z) for z in to_native(visible_zones)]
        if len(vis) != 3 or len(set(vis)) != 3:
            raise ValueError(
                f"visible_zones must contain 3 distinct zone IDs in 1..5, got {vis}."
            )
        if any(z < 1 or z > 5 for z in vis):
            raise ValueError(f"visible_zones IDs must be in 1..5, got {vis}.")
        if set(vis) & set(bp_sorted):
            raise ValueError(
                f"blind_pair {bp_sorted} and visible_zones {vis} must be disjoint."
            )
        if set(vis) | set(bp_sorted) != {1, 2, 3, 4, 5}:
            raise ValueError(
                f"Union of blind_pair {bp_sorted} and visible_zones {vis} must equal {{1,2,3,4,5}}."
            )
    return bp_sorted, vis


def _find_contiguous_runs(indices: np.ndarray) -> List[Tuple[int, int]]:
    """Find ``[start, end)`` positional spans in ``indices`` with strictly +1 consecutive steps."""
    n = int(len(indices))
    if n == 0:
        return []
    runs: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if int(indices[i]) != int(indices[i - 1]) + 1:
            runs.append((start, i))
            start = i
    runs.append((start, n))
    return runs


def sample_blind_label_mask(
    indices: np.ndarray,
    blind_label_frac: float,
    sampling_mode: str = "contiguous_survey",
    survey_seed: int = 42,
    block_size: int = BLOCK_SIZE,
) -> np.ndarray:
    """Deterministically build boolean blind-label mask over training positions.

    Uses an isolated ``np.random.default_rng(survey_seed)`` and never touches global RNG state.
    For ``contiguous_survey``, selected spans strictly stay inside contiguous temporal runs and
    never cross temporal gaps.
    """
    del block_size  # Kept in signature for API clarity; runs are inferred directly from indices.
    frac = validate_blind_label_frac(blind_label_frac)
    if sampling_mode not in VALID_SAMPLING_MODES:
        raise ValueError(
            f"Invalid sampling_mode={sampling_mode!r}. Expected one of {VALID_SAMPLING_MODES}."
        )

    idx = np.asarray(indices, dtype=np.int64)
    n = int(len(idx))
    mask = np.zeros(n, dtype=bool)
    if n == 0 or frac == 0.0:
        return mask
    if frac == 1.0:
        mask[:] = True
        return mask

    k = int(round(n * frac))
    k = max(1, min(k, n))
    rng = np.random.default_rng(int(survey_seed))

    if sampling_mode == "contiguous_survey":
        runs = _find_contiguous_runs(idx)
        eligible = [(s, e) for (s, e) in runs if (e - s) >= k]
        if eligible:
            # Weight selection uniformly across all valid contiguous window start positions.
            weights = np.asarray([(e - s) - k + 1 for (s, e) in eligible], dtype=np.int64)
            total_starts = int(weights.sum())
            pick = int(rng.integers(0, total_starts))
            cum = 0
            for (s, e), w in zip(eligible, weights.tolist()):
                if pick < cum + w:
                    offset = pick - cum
                    mask[s + offset : s + offset + k] = True
                    return mask
                cum += w
        # Fallback for short synthetic timelines where k exceeds every single contiguous run.
        order = rng.permutation(len(runs))
        remaining = k
        for r_idx in order:
            if remaining <= 0:
                break
            s, e = runs[int(r_idx)]
            run_len = e - s
            if run_len <= remaining:
                mask[s:e] = True
                remaining -= run_len
            else:
                offset = int(rng.integers(0, run_len - remaining + 1))
                mask[s + offset : s + offset + remaining] = True
                remaining = 0
        return mask

    # sampling_mode == "stratified_uniform"
    for j in range(k):
        lo = int(math.floor(j * n / k))
        hi = int(math.floor((j + 1) * n / k))
        hi = max(hi, lo + 1)
        pos = int(rng.integers(lo, min(hi, n)))
        mask[pos] = True
    return mask


class EpochSeededRandomSampler(Sampler[int]):
    """Deterministic per-epoch random permutation sampler derived from ``(base_seed, epoch)``.

    Ensures continuous training and epoch-boundary resume from ``last.ckpt`` produce identical
    batch index sequences on every epoch without touching global RNG state.
    """

    def __init__(self, num_samples: int, base_seed: int = 42, epoch: int = 0) -> None:
        self.num_samples = int(num_samples)
        self.base_seed = int(base_seed)
        self.epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.base_seed + self.epoch * 1_000_003)
        return iter(torch.randperm(self.num_samples, generator=gen).tolist())

    def __len__(self) -> int:
        return self.num_samples


class LabelBudgetDataset(Dataset):
    """Dataset returning strictly isolated visible/blind label dicts for Route 2.

    When ``expose_all_blind=False`` (all train/val splits with ``blind_label_frac < 1.0``),
    masked blind-zone labels are NEVER copied into ``self.blind_targets`` (left at ``0.0``).
    """

    def __init__(
        self,
        wifi_data: np.ndarray,
        visible_video: np.ndarray,
        labels_5zone: np.ndarray,
        blind_pair: Sequence[int],
        visible_zones: Sequence[int],
        sample_indices: np.ndarray,
        blind_label_mask: np.ndarray,
        split_name: str,
        expose_all_blind: bool = False,
    ) -> None:
        n = int(len(wifi_data))
        if visible_video.shape[0] != n or labels_5zone.shape[0] != n:
            raise ValueError(
                f"Array length mismatch in LabelBudgetDataset ({split_name}): "
                f"wifi={n}, video={visible_video.shape[0]}, labels={labels_5zone.shape[0]}"
            )
        if len(sample_indices) != n or len(blind_label_mask) != n:
            raise ValueError(
                f"Index/mask length mismatch in LabelBudgetDataset ({split_name}): "
                f"n={n}, indices={len(sample_indices)}, mask={len(blind_label_mask)}"
            )

        expected_channels = len(visible_zones) * 3
        if visible_video.ndim != 4 or visible_video.shape[1] != expected_channels:
            raise ValueError(
                f"Expected visible_video shape (N, {expected_channels}, H, W), "
                f"got {tuple(visible_video.shape)}"
            )
        if labels_5zone.ndim != 2 or labels_5zone.shape[1] != 5:
            raise ValueError(f"Expected labels_5zone shape (N, 5), got {tuple(labels_5zone.shape)}")

        self.split_name = str(split_name)
        self.blind_pair = [int(z) for z in blind_pair]
        self.visible_zones = [int(z) for z in visible_zones]
        self.blind_indices = [z - 1 for z in self.blind_pair]
        self.visible_indices = [z - 1 for z in self.visible_zones]

        self.wifi_data = np.ascontiguousarray(wifi_data, dtype=np.float32)
        self.visible_video = np.ascontiguousarray(visible_video, dtype=np.float32)
        self.sample_indices = np.ascontiguousarray(sample_indices, dtype=np.int64)
        mask_bool = np.ascontiguousarray(blind_label_mask, dtype=bool)
        self.blind_label_mask = mask_bool.astype(np.float32)

        # Always store visible zone labels (100% available in deployed visible cameras).
        self.visible_targets = np.ascontiguousarray(
            labels_5zone[:, self.visible_indices], dtype=np.float32
        )

        # Hard zero-leakage isolation: masked-out rows are NEVER read into blind_targets!
        self.blind_targets = np.zeros((n, len(self.blind_indices)), dtype=np.float32)
        if expose_all_blind:
            self.blind_targets[:] = np.asarray(
                labels_5zone[:, self.blind_indices], dtype=np.float32
            )
        elif np.any(mask_bool):
            self.blind_targets[mask_bool] = np.asarray(
                labels_5zone[mask_bool][:, self.blind_indices], dtype=np.float32
            )

    def __len__(self) -> int:
        return int(len(self.wifi_data))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "wifi": torch.from_numpy(self.wifi_data[idx]),
            "video": torch.from_numpy(self.visible_video[idx]),
            "visible_targets": torch.from_numpy(self.visible_targets[idx]),
            "blind_targets": torch.from_numpy(self.blind_targets[idx]),
            "blind_label_mask": torch.tensor(self.blind_label_mask[idx], dtype=torch.float32),
            "sample_index": torch.tensor(self.sample_indices[idx], dtype=torch.int64),
        }


def compute_visible_static_ratio(
    wifi_train: np.ndarray,
    visible_targets_train: np.ndarray,
    visible_spatial_mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Compute zero-label visible-zone count-to-WiFi-mass ratio strictly from train split.

    Args:
        wifi_train: ``(N_tr, 1, H, W)`` float32 raw WiFi density maps.
        visible_targets_train: ``(N_tr, num_vis)`` float32 visible zone ground-truth counts.
        visible_spatial_mask: Optional ``(H, W)`` float32 mask in ``[0, 1]`` for visible FoV.
            When ``None``, uses the full spatial map for global ratio scaling.
    """
    w = np.asarray(wifi_train, dtype=np.float64)
    if w.ndim == 4:
        w = w[:, 0]
    y_vis_sum = float(np.sum(np.asarray(visible_targets_train, dtype=np.float64)))
    if visible_spatial_mask is not None:
        m = np.asarray(visible_spatial_mask, dtype=np.float64)
        w_vis_sum = float(np.sum(w * m[None, :, :]))
    else:
        w_vis_sum = float(np.sum(w))
    ratio = y_vis_sum / max(w_vis_sum, eps)
    return {
        "ratio": float(ratio),
        "train_visible_count_sum": y_vis_sum,
        "train_visible_wifi_mass_sum": w_vis_sum,
    }


class LabelBudgetDataModule(LightningDataModule):
    """Strict anti-leakage Protocol B DataModule for Route 2 (``PB-Distill``)."""

    def __init__(
        self,
        data_dir: str = "data/adca",
        index_file: str = "trainidx15rand.mat",
        wifi_file: str = "des_maps_wifi_fz15_sigma2_bs1_sw60.mat",
        label_file: str = "gt_counts.mat",
        img_dir: str = "imgdata",
        video_type_no: int = 3,
        video_save_names: Sequence[str] = ("orig", "roi", "crop", "fg", "fgm"),
        split_protocol: str = "contiguous_guard",
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        sampling_mode: str = "contiguous_survey",
        survey_seed: int = 42,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        shuffle_train: bool = True,
        shuffle_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if split_protocol not in VALID_SPLIT_PROTOCOLS:
            raise ValueError(
                f"Route 2 strictly requires split_protocol in {VALID_SPLIT_PROTOCOLS}, "
                f"got {split_protocol!r}."
            )

        frac = validate_blind_label_frac(blind_label_frac)
        if sampling_mode not in VALID_SAMPLING_MODES:
            raise ValueError(
                f"Invalid sampling_mode={sampling_mode!r}. Expected one of {VALID_SAMPLING_MODES}."
            )
        bp_resolved, vis_resolved = resolve_zone_split(blind_pair, visible_zones)
        save_names_native = [str(s) for s in to_native(video_save_names)]
        eff_shuffle_seed = int(survey_seed if shuffle_seed is None else shuffle_seed)

        # Save ONLY native Python types so Lightning 2.6 weights_only=True load succeeds.
        self.save_hyperparameters(logger=False)
        self.hparams.clear()
        clean_hparams = {
            "data_dir": str(data_dir),
            "index_file": str(index_file),
            "wifi_file": str(wifi_file),
            "label_file": str(label_file),
            "img_dir": str(img_dir),
            "video_type_no": int(video_type_no),
            "video_save_names": save_names_native,
            "split_protocol": str(split_protocol),
            "blind_pair": bp_resolved,
            "visible_zones": vis_resolved,
            "blind_label_frac": float(frac),
            "sampling_mode": str(sampling_mode),
            "survey_seed": int(survey_seed),
            "batch_size": int(batch_size),
            "num_workers": int(num_workers),
            "pin_memory": bool(pin_memory),
            "shuffle_train": bool(shuffle_train),
            "shuffle_seed": eff_shuffle_seed,
        }
        self.hparams.update(clean_hparams)
        self._hparams_initial = to_native(clean_hparams)

        self.blind_pair: List[int] = bp_resolved
        self.visible_zones: List[int] = vis_resolved
        self.blind_label_frac: float = float(frac)
        self.sampling_mode: str = str(sampling_mode)
        self.survey_seed: int = int(survey_seed)

        self.data_train: Optional[LabelBudgetDataset] = None
        self.data_val: Optional[LabelBudgetDataset] = None
        self.data_test: Optional[LabelBudgetDataset] = None
        self.split_indices: Dict[str, np.ndarray] = {}
        self.train_blind_label_mask: Optional[np.ndarray] = None
        self.batch_size_per_device: int = int(batch_size)
        self._from_arrays: bool = False
        self._train_sampler: Optional[EpochSeededRandomSampler] = None
        self._train_epoch: int = 0

    @classmethod
    def from_arrays(
        cls,
        wifi_train: np.ndarray,
        vis_video_train: np.ndarray,
        labels_train: np.ndarray,
        train_indices: np.ndarray,
        wifi_val: np.ndarray,
        vis_video_val: np.ndarray,
        labels_val: np.ndarray,
        val_indices: np.ndarray,
        wifi_test: np.ndarray,
        vis_video_test: np.ndarray,
        labels_test: np.ndarray,
        test_indices: np.ndarray,
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        sampling_mode: str = "contiguous_survey",
        survey_seed: int = 42,
        batch_size: int = 32,
        shuffle_train: bool = False,
    ) -> "LabelBudgetDataModule":
        """Construct an in-memory DataModule directly from arrays (unit tests & synthetic runs)."""
        dm = cls(
            blind_pair=blind_pair,
            visible_zones=visible_zones,
            blind_label_frac=blind_label_frac,
            sampling_mode=sampling_mode,
            survey_seed=survey_seed,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
            shuffle_train=shuffle_train,
        )
        dm._from_arrays = True
        dm._build_datasets(
            wifi_train=wifi_train,
            vis_video_train=vis_video_train,
            labels_train=labels_train,
            tr_idx=np.asarray(train_indices, dtype=np.int64),
            wifi_val=wifi_val,
            vis_video_val=vis_video_val,
            labels_val=labels_val,
            va_idx=np.asarray(val_indices, dtype=np.int64),
            wifi_test=wifi_test,
            vis_video_test=vis_video_test,
            labels_test=labels_test,
            te_idx=np.asarray(test_indices, dtype=np.int64),
        )
        return dm

    def _build_datasets(
        self,
        wifi_train: np.ndarray,
        vis_video_train: np.ndarray,
        labels_train: np.ndarray,
        tr_idx: np.ndarray,
        wifi_val: np.ndarray,
        vis_video_val: np.ndarray,
        labels_val: np.ndarray,
        va_idx: np.ndarray,
        wifi_test: np.ndarray,
        vis_video_test: np.ndarray,
        labels_test: np.ndarray,
        te_idx: np.ndarray,
    ) -> None:
        train_mask = sample_blind_label_mask(
            indices=tr_idx,
            blind_label_frac=self.blind_label_frac,
            sampling_mode=self.sampling_mode,
            survey_seed=self.survey_seed,
        )
        self.train_blind_label_mask = train_mask.copy()

        full_budget = self.blind_label_frac >= 1.0
        val_mask = np.ones(len(va_idx), dtype=bool) if full_budget else np.zeros(len(va_idx), dtype=bool)
        test_mask = np.ones(len(te_idx), dtype=bool)

        self.data_train = LabelBudgetDataset(
            wifi_data=wifi_train,
            visible_video=vis_video_train,
            labels_5zone=labels_train,
            blind_pair=self.blind_pair,
            visible_zones=self.visible_zones,
            sample_indices=tr_idx,
            blind_label_mask=train_mask,
            split_name="train",
            expose_all_blind=full_budget,
        )
        self.data_val = LabelBudgetDataset(
            wifi_data=wifi_val,
            visible_video=vis_video_val,
            labels_5zone=labels_val,
            blind_pair=self.blind_pair,
            visible_zones=self.visible_zones,
            sample_indices=va_idx,
            blind_label_mask=val_mask,
            split_name="val",
            expose_all_blind=full_budget,
        )
        self.data_test = LabelBudgetDataset(
            wifi_data=wifi_test,
            visible_video=vis_video_test,
            labels_5zone=labels_test,
            blind_pair=self.blind_pair,
            visible_zones=self.visible_zones,
            sample_indices=te_idx,
            blind_label_mask=test_mask,
            split_name="test",
            expose_all_blind=True,
        )
        self.split_indices = {"train": tr_idx, "val": va_idx, "test": te_idx}

    def prepare_data(self) -> None:
        if self._from_arrays:
            return
        if not os.path.isdir(self.hparams["data_dir"]):
            raise FileNotFoundError(f"Data directory not found: {self.hparams['data_dir']}")

    def setup(self, stage: Optional[str] = None) -> None:
        del stage
        if self.trainer is not None:
            bs = int(self.hparams["batch_size"])
            if bs % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({bs}) is not divisible by world_size ({self.trainer.world_size})."
                )
            self.batch_size_per_device = bs // self.trainer.world_size

        if self.data_train is not None:
            return

        data_dir = str(self.hparams["data_dir"])
        index_path = os.path.join(data_dir, str(self.hparams["index_file"]))
        wifi_path = os.path.join(data_dir, str(self.hparams["wifi_file"]))
        label_path = os.path.join(data_dir, str(self.hparams["label_file"]))
        img_data_dir = os.path.join(data_dir, str(self.hparams["img_dir"]))
        video_prefix = str(self.hparams["video_save_names"][int(self.hparams["video_type_no"]) - 1])

        trainidx, testidx = load_split_indices(index_path)
        tr_idx, va_idx, te_idx = get_protocol_b_splits()
        wifi_all = load_wifi_array(wifi_path)
        raw_gt = load_raw_gt_counts(label_path)

        # Split & mask FIRST; validate finite visible columns on all splits, and check
        # sum(S1..S5) == Total ONLY on rows permitted to expose all 5 zones!
        vis_cols = [z - 1 for z in self.visible_zones]
        for s_name, s_idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
            if not np.all(np.isfinite(raw_gt[s_idx][:, vis_cols])):
                raise ValueError(f"Non-finite visible zone label detected in {s_name} split.")

        train_mask = sample_blind_label_mask(
            indices=tr_idx,
            blind_label_frac=self.blind_label_frac,
            sampling_mode=self.sampling_mode,
            survey_seed=self.survey_seed,
        )
        full_budget = self.blind_label_frac >= 1.0
        _assert_gt_identity_on_rows(raw_gt[te_idx], None, "test")
        if full_budget:
            _assert_gt_identity_on_rows(raw_gt[tr_idx], None, "train")
            _assert_gt_identity_on_rows(raw_gt[va_idx], None, "val")
        elif np.any(train_mask):
            _assert_gt_identity_on_rows(raw_gt[tr_idx], train_mask, "train_labeled")

        # Load ONLY visible zone cameras (exact 1-based mapping: z -> crop_video{z}).
        cam_full = [
            reconstruct_full_video(img_data_dir, video_prefix, int(cam_id), trainidx, testidx)
            for cam_id in self.visible_zones
        ]
        vis_video_all = np.concatenate(cam_full, axis=1)  # (2280, 3*num_vis, 80, 160)

        labels_5zone_tr = raw_gt[tr_idx, :5].astype(np.float32)
        labels_5zone_va = raw_gt[va_idx, :5].astype(np.float32)
        labels_5zone_te = raw_gt[te_idx, :5].astype(np.float32)

        self._build_datasets(
            wifi_train=wifi_all[tr_idx],
            vis_video_train=vis_video_all[tr_idx],
            labels_train=labels_5zone_tr,
            tr_idx=tr_idx,
            wifi_val=wifi_all[va_idx],
            vis_video_val=vis_video_all[va_idx],
            labels_val=labels_5zone_va,
            va_idx=va_idx,
            wifi_test=wifi_all[te_idx],
            vis_video_test=vis_video_all[te_idx],
            labels_test=labels_5zone_te,
            te_idx=te_idx,
        )

    def set_train_epoch(self, epoch: int) -> None:
        """Advance deterministic train sampler epoch for exact resume reproducibility."""
        self._train_epoch = int(epoch)
        if self._train_sampler is not None:
            self._train_sampler.set_epoch(self._train_epoch)

    def train_dataloader(self) -> DataLoader[Any]:
        if self.data_train is None:
            raise RuntimeError("Train dataset not initialized. Call setup() first.")
        if bool(self.hparams["shuffle_train"]):
            self._train_sampler = EpochSeededRandomSampler(
                num_samples=len(self.data_train),
                base_seed=int(self.hparams["shuffle_seed"]),
                epoch=self._train_epoch,
            )
            return DataLoader(
                dataset=self.data_train,
                batch_size=self.batch_size_per_device,
                num_workers=int(self.hparams["num_workers"]),
                pin_memory=bool(self.hparams["pin_memory"]),
                sampler=self._train_sampler,
                shuffle=False,
            )
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=int(self.hparams["num_workers"]),
            pin_memory=bool(self.hparams["pin_memory"]),
            shuffle=False,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        if self.data_val is None:
            raise RuntimeError("Val dataset not initialized. Call setup() first.")
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=int(self.hparams["num_workers"]),
            pin_memory=bool(self.hparams["pin_memory"]),
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        if self.data_test is None:
            raise RuntimeError("Test dataset not initialized. Call setup() first.")
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=int(self.hparams["num_workers"]),
            pin_memory=bool(self.hparams["pin_memory"]),
            shuffle=False,
        )

    def get_summary(self) -> Dict[str, Any]:
        """Return JSON-serializable summary of split and blind-label budget."""
        mask = self.train_blind_label_mask
        n_train = int(len(mask)) if mask is not None else 0
        n_labeled = int(mask.sum()) if mask is not None else 0
        return {
            "split_protocol": str(self.hparams["split_protocol"]),
            "blind_pair": list(self.blind_pair),
            "visible_zones": list(self.visible_zones),
            "blind_label_frac": float(self.blind_label_frac),
            "sampling_mode": str(self.sampling_mode),
            "survey_seed": int(self.survey_seed),
            "num_train": n_train,
            "num_train_blind_labeled": n_labeled,
            "num_val": int(len(self.data_val)) if self.data_val is not None else 0,
            "num_test": int(len(self.data_test)) if self.data_test is not None else 0,
        }
