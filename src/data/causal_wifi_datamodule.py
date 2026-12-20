"""Causal WiFi temporal stacking utilities and datasets for HDANet M02.

Important empirical note (Block 0 data audit):
    ``des_maps_wifi_fz15_sigma2_bs1.mat`` is NOT an unwindowed 1-second raw packet
    map. It is a ``~30s`` sliding-window deduplicated-MAC density map sampled at
    1 Hz (mean frame sum ``119.12``, zero-frame rate ``0%``, ``62`` devices present
    at ``t=0``, peak lag ``-14s`` relative to visual ``gt_total``). By contrast,
    ``des_maps_wifi_fz15_sigma2_bs1_sw60.mat`` uses a ``60s`` sliding window (mean
    frame sum ``213.83``, peak lag ``-28s``).

    Raw HDF5 ``des_maps`` has shape ``(80, 140, 2280)`` ``float64`` and is aligned
    via ``np.transpose`` inside :func:`src.data.fusion_datamodule.load_wifi_array`
    to ``(2280, 1, 140, 80)`` ``float32`` (cosine similarity ``0.9348`` vs ``sw60``
    without flipping — never flip the spatial axes).

    Under Protocol B (``contiguous_guard``), the minimum cross-split separation
    is ``77s``. Stacking a causal history of length ``K <= 30`` on top of ``bs1``'s
    ``~30s`` inherent window yields an effective support of at most
    ``~30 + K - 1 <= 59s < 77s`` (and for ``K <= 46``, ``<= 75s < 77s``), preserving
    strictly zero cross-split raw-second overlap.
"""

import hashlib
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.fusion_datamodule import (
    get_protocol_b_splits,
    load_labels_array,
    load_wifi_array,
)

# Minimum cross-split separation in Protocol B (contiguous_guard) is 77s (block 10 ends
# at t=835, block 12 starts at t=912). With bs1's ~30s inherent sliding window, K <= 46
# keeps effective support length 30 + K - 1 <= 75s < 77s.
PROTOCOL_B_MAX_CAUSAL_K = 46
DEFAULT_INHERENT_WIFI_WINDOW_S = 30
DEFAULT_MAX_K_REF = 30
DEFAULT_BS1_WIFI_FILE = "des_maps_wifi_fz15_sigma2_bs1.mat"

_SW_WINDOW_RE = re.compile(r"(?:^|[^a-z0-9])sw(\d+)(?:[^a-z0-9]|$)")
_BS1_MARKER_RE = re.compile(r"(?:^|[^a-z0-9])bs1(?:[^a-z0-9]|$)")


def infer_inherent_wifi_window_s(wifi_file: str) -> Optional[int]:
    """Infer inherent sliding window duration (s) from WiFi filename basename, or ``None``.

    Rules (case-insensitive on basename without extension):
      - ``sw<N>`` token (e.g. ``des_maps_wifi_fz15_sigma2_bs1_sw60.mat``) -> ``N`` (``60``).
      - ``bs1`` token without ``sw<N>`` (e.g. ``des_maps_wifi_fz15_sigma2_bs1.mat``) -> ``30``.
      - Any other filename without ``sw<N>`` / ``bs1`` markers -> ``None`` (unknown).
    """
    stem = os.path.splitext(os.path.basename(str(wifi_file)))[0].lower()
    m_sw = _SW_WINDOW_RE.search(stem)
    if m_sw:
        inferred = int(m_sw.group(1))
        if inferred < 1:
            raise ValueError(
                f"Invalid sliding window token sw{m_sw.group(1)} in wifi_file {wifi_file!r}."
            )
        return inferred
    if _BS1_MARKER_RE.search(stem):
        return DEFAULT_INHERENT_WIFI_WINDOW_S
    return None


def resolve_inherent_wifi_window_s(
    wifi_file: str,
    inherent_wifi_window_s: Optional[int] = None,
) -> int:
    """Resolve effective inherent WiFi sliding window (s) and reject conflicting overrides.

    When ``inherent_wifi_window_s`` is ``None``, infers from ``wifi_file`` (defaulting to
    ``30`` only when the filename carries no recognized ``sw<N>`` or ``bs1`` marker).
    When an explicit integer is passed and disagrees with a known filename marker
    (e.g. passing ``30`` for ``*_sw60.mat`` or ``60`` for ``*_bs1.mat``), raises
    ``ValueError`` immediately.
    """
    inferred = infer_inherent_wifi_window_s(wifi_file)
    if inherent_wifi_window_s is None:
        return inferred if inferred is not None else DEFAULT_INHERENT_WIFI_WINDOW_S

    explicit = validate_positive_int(inherent_wifi_window_s, "inherent_wifi_window_s")
    if inferred is not None and explicit != inferred:
        raise ValueError(
            f"Conflicting inherent_wifi_window_s={explicit} for wifi_file {wifi_file!r}: "
            f"filename implies inherent sliding window {inferred}s. "
            f"Refusing to override a known WiFi window duration."
        )
    return explicit


def compute_indices_sha256(indices: Sequence[int]) -> str:
    """Return a deterministic SHA-256 hex digest for an ordered 1D index array."""
    arr = np.asarray(indices, dtype=np.int64).ravel()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def validate_causal_window_k(causal_window_k: int) -> int:
    """Validate that ``causal_window_k`` is a positive integer (rejecting booleans)."""
    if isinstance(causal_window_k, bool) or not isinstance(causal_window_k, (int, np.integer)):
        raise ValueError(
            f"causal_window_k must be a positive int, got {causal_window_k!r} "
            f"(type={type(causal_window_k).__name__})."
        )
    k = int(causal_window_k)
    if k < 1:
        raise ValueError(f"causal_window_k must be >= 1, got {k}.")
    return k


def validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be a positive int, got {value!r} (type={type(value).__name__})."
        )
    iv = int(value)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}.")
    return iv


def normalize_wifi_3d(wifi_all: np.ndarray) -> np.ndarray:
    """Normalize WiFi density array to contiguous float32 shape ``(T, H, W)``."""
    arr = np.asarray(wifi_all, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected single-channel WiFi array (T, 1, H, W), got {arr.shape}.")
        arr = arr[:, 0, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected WiFi array shaped (T, H, W) or (T, 1, H, W), got {arr.shape}.")
    return np.ascontiguousarray(arr)


def compute_support_indices(indices: Sequence[int], support_len: int) -> Set[int]:
    """Compute causal support set ``U_{t in indices} {max(0, t - j) : 0 <= j < support_len}``."""
    s_len = validate_positive_int(support_len, "support_len")
    support: Set[int] = set()
    for t_raw in indices:
        t = int(t_raw)
        start = max(0, t - s_len + 1)
        support.update(range(start, t + 1))
    return support


def assert_causal_splits_disjoint(
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    causal_window_k: int,
    inherent_wifi_window_s: int = DEFAULT_INHERENT_WIFI_WINDOW_S,
    split_protocol: str = "contiguous_guard",
    max_allowed_k: int = PROTOCOL_B_MAX_CAUSAL_K,
) -> Dict[str, Any]:
    """Enforce Protocol B zero cross-split overlap for both stack and inherent WiFi supports.

    Under ``contiguous_guard`` (Protocol B):
      1. ``causal_window_k <= max_allowed_k`` (default 46, keeping ``~30 + K - 1 <= 75 < 77s``).
      2. Causal stack index sets ``S_split = U_{t in split} {max(0, t - j) : 0 <= j < K}``
         must be pairwise strictly disjoint across train, val, and test.
      3. Effective support sets ``E_split = U_{t in split} {max(0, t - j) : 0 <= j < K + W - 1}``
         (where ``W = inherent_wifi_window_s``, default 30 for ``bs1.mat``) must also be
         pairwise strictly disjoint across train, val, and test.
    """
    k = validate_causal_window_k(causal_window_k)
    inherent_w = validate_positive_int(inherent_wifi_window_s, "inherent_wifi_window_s")
    max_k = validate_positive_int(max_allowed_k, "max_allowed_k")

    if split_protocol != "contiguous_guard":
        return {
            "checked": False,
            "split_protocol": split_protocol,
            "causal_window_k": k,
            "inherent_wifi_window_s": inherent_w,
        }

    if k > max_k:
        raise ValueError(
            f"Protocol B causal window violation: causal_window_k={k} exceeds maximum "
            f"safe limit {max_k} (Protocol B min gap is 77s; bs1 inherent window is ~30s, "
            f"so K <= 46 ensures total support ~30 + K - 1 <= 75s < 77s)."
        )

    splits = {
        "train": np.asarray(train_idx, dtype=np.int64),
        "val": np.asarray(val_idx, dtype=np.int64),
        "test": np.asarray(test_idx, dtype=np.int64),
    }
    for name, idx in splits.items():
        if len(idx) == 0:
            raise ValueError(f"Empty '{name}' split during causal overlap assertion.")

    # 1) Exact causal stack index support [max(0, t-K+1) .. t]
    stack_supports = {name: compute_support_indices(idx, k) for name, idx in splits.items()}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        overlap = stack_supports[a] & stack_supports[b]
        if overlap:
            raise ValueError(
                f"Causal stack overlap detected between '{a}' and '{b}' for K={k}: "
                f"{len(overlap)} shared indices (sample: {sorted(overlap)[:5]})."
            )

    # 2) Effective temporal support including inherent WiFi sliding window
    effective_len = k + inherent_w - 1
    eff_supports = {
        name: compute_support_indices(idx, effective_len) for name, idx in splits.items()
    }
    for a, b in pairs:
        overlap = eff_supports[a] & eff_supports[b]
        if overlap:
            raise ValueError(
                f"Effective temporal support overlap detected between '{a}' and '{b}' "
                f"(K={k}, inherent_wifi_window_s={inherent_w}, effective_len={effective_len}): "
                f"{len(overlap)} shared seconds (sample: {sorted(overlap)[:5]})."
            )

    return {
        "checked": True,
        "split_protocol": split_protocol,
        "causal_window_k": k,
        "inherent_wifi_window_s": inherent_w,
        "effective_support_len": effective_len,
        "max_allowed_k": max_k,
        "stack_support_sizes": {name: len(s) for name, s in stack_supports.items()},
        "effective_support_sizes": {name: len(s) for name, s in eff_supports.items()},
        "pairwise_stack_overlap": 0,
        "pairwise_effective_overlap": 0,
    }


def filter_causal_train_indices(
    train_idx: Sequence[int],
    causal_window_k: int,
    drop_incomplete_train_prefix: bool = True,
    max_k_ref: int = DEFAULT_MAX_K_REF,
) -> np.ndarray:
    """Filter training indices to drop incomplete causal prefixes when enabled.

    When ``drop_incomplete_train_prefix=True``, drops all samples with
    ``t < max(causal_window_k - 1, max_k_ref - 1)``. For example, with
    ``max_k_ref=30``, all ``K in {1, 5, 10, 20, 30}`` drop ``t < 29`` so they share
    the exact same training sample set. If ``max_k_ref < causal_window_k``, the
    cutoff safely uses ``max(causal_window_k - 1, max_k_ref - 1)`` so no training
    sample for the requested ``K`` is left with an incomplete window.
    """
    k = validate_causal_window_k(causal_window_k)
    ref_k = validate_positive_int(max_k_ref, "max_k_ref")
    idx = np.asarray(train_idx, dtype=np.int64)
    if not drop_incomplete_train_prefix:
        return idx

    min_t = max(k - 1, ref_k - 1)
    filtered = idx[idx >= min_t]
    if len(filtered) == 0:
        raise ValueError(
            f"All training indices were dropped by prefix cutoff t >= {min_t} "
            f"(causal_window_k={k}, max_k_ref={ref_k})."
        )
    return filtered


def build_causal_wifi_stack_at(
    wifi_all_3d: np.ndarray,
    t: int,
    causal_window_k: int,
) -> np.ndarray:
    """Build strictly causal WiFi stack ``[wifi[t-K+1], ..., wifi[t]]`` of shape ``(K, H, W)``.

    Temporal channel order is strictly **oldest to newest**:
      - Channel ``0``: ``t - K + 1`` (clamped to ``0`` via causal first-frame replication)
      - Channel ``K - 1``: ``t`` (current frame, lag ``0``)

    Never accesses any frame with index ``> t``.
    """
    k = validate_causal_window_k(causal_window_k)
    t_int = int(t)
    if t_int < 0 or t_int >= wifi_all_3d.shape[0]:
        raise IndexError(f"Timestep t={t_int} out of bounds for length {wifi_all_3d.shape[0]}.")
    if k == 1:
        return np.ascontiguousarray(wifi_all_3d[t_int : t_int + 1], dtype=np.float32)

    lags = np.arange(k - 1, -1, -1, dtype=np.int64)
    frame_idx = np.maximum(0, t_int - lags)
    return np.ascontiguousarray(wifi_all_3d[frame_idx], dtype=np.float32)


def build_causal_wifi_stacks(
    wifi_all: np.ndarray,
    indices: Sequence[int],
    causal_window_k: int,
) -> np.ndarray:
    """Vectorized construction of causal WiFi stacks shaped ``(N, K, H, W)`` in float32."""
    wifi_3d = normalize_wifi_3d(wifi_all)
    k = validate_causal_window_k(causal_window_k)
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError(f"Expected 1D indices array, got shape {idx.shape}.")
    if len(idx) == 0:
        return np.empty((0, k, wifi_3d.shape[1], wifi_3d.shape[2]), dtype=np.float32)
    if np.any(idx < 0) or np.any(idx >= wifi_3d.shape[0]):
        raise IndexError(
            f"Indices out of bounds for WiFi length {wifi_3d.shape[0]}: "
            f"min={int(idx.min())}, max={int(idx.max())}."
        )
    lags = np.arange(k - 1, -1, -1, dtype=np.int64)
    gather_idx = np.maximum(0, idx[:, None] - lags[None, :])  # (N, K), oldest -> newest
    return np.ascontiguousarray(wifi_3d[gather_idx], dtype=np.float32)


class CausalWifiDataset(Dataset):
    """Unimodal causal WiFi dataset yielding ``(wifi_stack[K, 140, 80], label)``."""

    def __init__(
        self,
        wifi_all: np.ndarray,
        labels_all: np.ndarray,
        indices: Sequence[int],
        causal_window_k: int = 1,
    ) -> None:
        self.wifi_all = normalize_wifi_3d(wifi_all)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.causal_window_k = validate_causal_window_k(causal_window_k)
        labels_arr = np.asarray(labels_all, dtype=np.float32)
        self.labels = np.ascontiguousarray(labels_arr[self.indices])
        self._lags = np.arange(self.causal_window_k - 1, -1, -1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t = int(self.indices[idx])
        frame_idx = np.maximum(0, t - self._lags)
        stack = np.ascontiguousarray(self.wifi_all[frame_idx], dtype=np.float32)
        target = np.ascontiguousarray(self.labels[idx], dtype=np.float32)
        return torch.from_numpy(stack), torch.from_numpy(target)


class CausalFusionArrayDataset(Dataset):
    """Multi-modal dataset yielding ``((wifi_stack[K, 140, 80], video), labels_5zone)``."""

    def __init__(
        self,
        wifi_all: np.ndarray,
        video_all: Optional[np.ndarray],
        labels_all: np.ndarray,
        indices: Sequence[int],
        causal_window_k: int = 1,
    ) -> None:
        self.wifi_all = normalize_wifi_3d(wifi_all)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.causal_window_k = validate_causal_window_k(causal_window_k)
        self.video_data = (
            np.ascontiguousarray(video_all[self.indices]) if video_all is not None else None
        )
        self.labels = np.ascontiguousarray(np.asarray(labels_all, dtype=np.float32)[self.indices])
        self._lags = np.arange(self.causal_window_k - 1, -1, -1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        t = int(self.indices[idx])
        frame_idx = np.maximum(0, t - self._lags)
        wdm = torch.from_numpy(np.ascontiguousarray(self.wifi_all[frame_idx], dtype=np.float32))
        if self.video_data is not None:
            img = torch.from_numpy(np.ascontiguousarray(self.video_data[idx])).to(torch.float32)
        else:
            img = torch.empty((0, 80, 160), dtype=torch.float32)
        target = torch.from_numpy(np.ascontiguousarray(self.labels[idx])).to(torch.float32)
        return (wdm, img), target


class CausalWifiDataModule(LightningDataModule):
    """Protocol B ``LightningDataModule`` for unimodal causal WiFi density maps (``bs1``).

    ``des_maps_wifi_fz15_sigma2_bs1.mat`` is a ``~30s`` sliding-window deduplicated-MAC
    density map sampled at 1 Hz (peak lag ``-14s``), NOT an unwindowed 1s packet map.
    """

    def __init__(
        self,
        data_dir: str = "data/adca",
        wifi_file: str = DEFAULT_BS1_WIFI_FILE,
        label_file: str = "gt_counts.mat",
        causal_window_k: int = 1,
        drop_incomplete_train_prefix: bool = True,
        max_k_ref: int = DEFAULT_MAX_K_REF,
        inherent_wifi_window_s: Optional[int] = None,
        split_protocol: str = "contiguous_guard",
        batch_size: int = 128,
        num_workers: int = 0,
        pin_memory: bool = False,
        shuffle_train: bool = True,
    ) -> None:
        super().__init__()
        if split_protocol != "contiguous_guard":
            raise ValueError(
                f"CausalWifiDataModule only supports split_protocol='contiguous_guard', "
                f"got {split_protocol!r}."
            )
        validate_causal_window_k(causal_window_k)
        validate_positive_int(max_k_ref, "max_k_ref")
        resolved_inherent_w = resolve_inherent_wifi_window_s(wifi_file, inherent_wifi_window_s)
        self.save_hyperparameters(logger=False)
        self.resolved_inherent_wifi_window_s = resolved_inherent_w

        self.data_train: Optional[CausalWifiDataset] = None
        self.data_val: Optional[CausalWifiDataset] = None
        self.data_test: Optional[CausalWifiDataset] = None
        self.split_indices: Dict[str, np.ndarray] = {}
        self.overlap_report: Dict[str, Any] = {}

    def prepare_data(self) -> None:
        if not os.path.isdir(self.hparams.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.hparams.data_dir}")

    def setup(self, stage: Optional[str] = None) -> None:
        if self.data_train is not None:
            return

        wifi_path = os.path.join(self.hparams.data_dir, self.hparams.wifi_file)
        label_path = os.path.join(self.hparams.data_dir, self.hparams.label_file)
        wifi_all = load_wifi_array(wifi_path)
        labels_all = load_labels_array(label_path)

        tr_idx_raw, va_idx, te_idx = get_protocol_b_splits()
        tr_idx = filter_causal_train_indices(
            tr_idx_raw,
            causal_window_k=int(self.hparams.causal_window_k),
            drop_incomplete_train_prefix=bool(self.hparams.drop_incomplete_train_prefix),
            max_k_ref=int(self.hparams.max_k_ref),
        )
        resolved_inherent_w = resolve_inherent_wifi_window_s(
            self.hparams.wifi_file, self.hparams.inherent_wifi_window_s
        )
        self.resolved_inherent_wifi_window_s = resolved_inherent_w
        self.overlap_report = assert_causal_splits_disjoint(
            tr_idx,
            va_idx,
            te_idx,
            causal_window_k=int(self.hparams.causal_window_k),
            inherent_wifi_window_s=resolved_inherent_w,
            split_protocol=str(self.hparams.split_protocol),
        )

        k = int(self.hparams.causal_window_k)
        self.data_train = CausalWifiDataset(wifi_all, labels_all, tr_idx, causal_window_k=k)
        self.data_val = CausalWifiDataset(wifi_all, labels_all, va_idx, causal_window_k=k)
        self.data_test = CausalWifiDataset(wifi_all, labels_all, te_idx, causal_window_k=k)
        self.split_indices = {"train": tr_idx, "val": va_idx, "test": te_idx}

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=int(self.hparams.batch_size),
            num_workers=int(self.hparams.num_workers),
            pin_memory=bool(self.hparams.pin_memory),
            shuffle=bool(self.hparams.shuffle_train),
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=int(self.hparams.batch_size),
            num_workers=int(self.hparams.num_workers),
            pin_memory=bool(self.hparams.pin_memory),
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=int(self.hparams.batch_size),
            num_workers=int(self.hparams.num_workers),
            pin_memory=bool(self.hparams.pin_memory),
            shuffle=False,
        )
