"""M22 / A_10: Fixed unseen total mass H(t) spatial allocation test.

Given frozen Protocol B B0 WiFi-only unseen total mass
``H(t) = max(pred_B0_S1(t) + pred_B0_S2(t), 0.0)`` and frozen visible zone
predictions ``S3/S4/S5``, this module compares 5 fair share-allocation controls
using single-layer Linear + Sigmoid share models fit strictly on Protocol B
training indices, with regularization selected strictly on Protocol B validation
indices and zero leakage from validation or test splits.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import scipy.io as scio
from scipy.optimize import minimize

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    PROTOCOL_B_GUARD_BLOCKS,
    PROTOCOL_B_TEST_BLOCKS,
    PROTOCOL_B_TRAIN_BLOCKS,
    PROTOCOL_B_VAL_BLOCKS,
    TOTAL_TIMESTEPS,
    assert_min_temporal_gap,
    get_protocol_b_splits,
    load_split_indices,
    reconstruct_full_video,
)

SPLIT_PROTOCOL = "contiguous_guard"
EVALUATION_TYPE = "real_gt"
DEFAULT_VIDEO_LIST: Tuple[int, ...] = (3, 5, 4, 2, 1)
SEEN_ZONE_INDICES: Tuple[int, ...] = (2, 4, 3)  # S3, S5, S4 (0-based)
UNSEEN_ZONE_INDICES: Tuple[int, ...] = (0, 1)  # S1, S2 (0-based)
CONTROL_NAMES: Tuple[str, ...] = (
    "orig_b0_split",
    "train_const_share",
    "video_only_share",
    "wifi_only_spatial_share",
    "video_plus_norm_wifi_share",
)
LEARNED_CONTROLS: Tuple[str, ...] = (
    "video_only_share",
    "wifi_only_spatial_share",
    "video_plus_norm_wifi_share",
)
WIFI_CONTROLS: Tuple[str, ...] = (
    "wifi_only_spatial_share",
    "video_plus_norm_wifi_share",
)
DEFAULT_REG_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
VALID_LOSS_TYPES: Tuple[str, ...] = ("weighted_l1", "weighted_bce")
VALID_WEIGHT_MODES: Tuple[str, ...] = ("gt_mass", "h_mass")

WIFI_RAW_H = 140
WIFI_RAW_W = 80
WIFI_BLOCK_SIZE = 20
WIFI_GRID_H = WIFI_RAW_H // WIFI_BLOCK_SIZE  # 7
WIFI_GRID_W = WIFI_RAW_W // WIFI_BLOCK_SIZE  # 4
WIFI_SPATIAL_DIM = WIFI_GRID_H * WIFI_GRID_W  # 28
NORM_EPS = 1e-8
STD_FLOOR = 1e-8


# ---------------------------------------------------------------------------
# Metadata & parsing helpers
# ---------------------------------------------------------------------------
def get_git_commit(repo_root: Optional[Union[str, Path]] = None) -> str:
    """Return current HEAD commit SHA, or ``'unknown'`` if git is unavailable."""
    cwd = str(repo_root) if repo_root is not None else str(Path(__file__).resolve().parents[2])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        sha = out.strip()
        return sha if sha else "unknown"
    except Exception:
        return "unknown"


def parse_reg_grid(reg_grid: Union[str, Sequence[float]]) -> Tuple[float, ...]:
    """Parse a comma-separated string or sequence into a tuple of non-negative floats."""
    if isinstance(reg_grid, str):
        values = [float(tok.strip()) for tok in reg_grid.split(",") if tok.strip()]
    else:
        values = [float(v) for v in reg_grid]
    if not values:
        raise ValueError("reg_grid must contain at least one regularization value.")
    for v in values:
        if not np.isfinite(v) or v < 0.0:
            raise ValueError(f"Invalid regularization value {v!r}; expected finite >= 0.")
    return tuple(values)


def parse_perturbed_wifi_paths(
    items: Optional[Sequence[str]],
) -> List[Tuple[str, str]]:
    """Parse repeatable or comma-separated ``name=path`` specs into ``[(name, path), ...]``."""
    if not items:
        return []
    parsed: List[Tuple[str, str]] = []
    seen_names: set[str] = set()
    for raw_item in items:
        for token in raw_item.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(
                    f"Invalid --perturbed-wifi-paths entry {tok!r}; expected 'name=path'."
                )
            name, path = tok.split("=", 1)
            name = name.strip()
            path = path.strip()
            if not name or not path:
                raise ValueError(
                    f"Invalid --perturbed-wifi-paths entry {tok!r}; both name and path are required."
                )
            if name in seen_names:
                raise ValueError(f"Duplicate perturbation name {name!r}.")
            seen_names.add(name)
            parsed.append((name, path))
    return parsed


# ---------------------------------------------------------------------------
# Flexible MAT / HDF5 / NPZ / NPY loaders
# ---------------------------------------------------------------------------
def _is_hdf5_file(path: Path) -> bool:
    try:
        return bool(h5py.is_hdf5(str(path)))
    except Exception:
        return False


def _load_mat_dict_or_h5_dataset(
    path: Union[str, Path],
    candidate_keys: Sequence[str],
    allow_single_fallback: bool = True,
) -> Tuple[np.ndarray, str, bool]:
    """Load an array from either an HDF5 v7.3 MAT file or a scipy MAT file.

    Returns ``(array, key_used, is_hdf5)``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MAT file not found: {p}")

    if _is_hdf5_file(p):
        with h5py.File(str(p), "r") as fh:
            for key in candidate_keys:
                if key in fh and isinstance(fh[key], h5py.Dataset):
                    return np.asarray(fh[key]), key, True
            if allow_single_fallback:
                data_keys = [
                    k
                    for k in fh.keys()
                    if not k.startswith("#") and isinstance(fh[k], h5py.Dataset)
                ]
                if len(data_keys) == 1:
                    k = data_keys[0]
                    return np.asarray(fh[k]), k, True
            raise KeyError(
                f"None of keys {list(candidate_keys)} found in HDF5 MAT file {p}; "
                f"available keys: {list(fh.keys())}"
            )
    else:
        mat = scio.loadmat(str(p))
        for key in candidate_keys:
            if key in mat:
                return np.asarray(mat[key]), key, False
        if allow_single_fallback:
            data_keys = [k for k in mat.keys() if not k.startswith("__")]
            if len(data_keys) == 1:
                k = data_keys[0]
                return np.asarray(mat[k]), k, False
        raise KeyError(
            f"None of keys {list(candidate_keys)} found in MAT file {p}; "
            f"available keys: {[k for k in mat.keys() if not k.startswith('__')]}"
        )


def load_gt_counts(gt_path: Union[str, Path]) -> np.ndarray:
    """Load ``gt_counts`` shaped ``(2280, 5)`` in float64 and verify exact sum invariant.

    Supports both scipy MAT files and MATLAB v7.3 HDF5 MAT files.
    """
    raw, key, is_h5 = _load_mat_dict_or_h5_dataset(
        gt_path, candidate_keys=("gt_counts",), allow_single_fallback=False
    )
    if is_h5 and raw.ndim == 2 and raw.shape[0] == 6 and raw.shape[1] == TOTAL_TIMESTEPS:
        raw = np.transpose(raw)
    elif raw.ndim == 2 and raw.shape == (6, TOTAL_TIMESTEPS):
        raw = np.transpose(raw)

    if raw.ndim != 2 or raw.shape != (TOTAL_TIMESTEPS, 6):
        raise ValueError(
            f"Expected '{key}' with shape ({TOTAL_TIMESTEPS}, 6) in {gt_path}, got {raw.shape}."
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"Non-finite values found in '{key}' of {gt_path}.")

    raw_f = raw.astype(np.float64)
    if not np.allclose(raw_f[:, :5].sum(axis=1), raw_f[:, 5], atol=1e-4):
        raise AssertionError("GT invariant violated: sum(gt_counts[:, :5]) != gt_counts[:, 5]")
    return raw_f[:, :5].copy()


def _scatter_preds(
    out: np.ndarray,
    populated: np.ndarray,
    preds: np.ndarray,
    indices: np.ndarray,
    source_desc: str,
) -> None:
    preds_f = np.asarray(preds, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if preds_f.ndim != 2 or preds_f.shape[1] != 5:
        raise ValueError(
            f"Expected predictions shaped (N, 5) in {source_desc}, got {preds_f.shape}."
        )
    if len(preds_f) != len(idx):
        raise ValueError(
            f"Prediction count ({len(preds_f)}) != index count ({len(idx)}) in {source_desc}."
        )
    if len(idx) == 0:
        raise ValueError(f"Empty prediction array in {source_desc}.")
    if np.any(idx < 0) or np.any(idx >= TOTAL_TIMESTEPS):
        raise ValueError(f"Out-of-range timestep indices in {source_desc}.")
    if len(np.unique(idx)) != len(idx):
        raise ValueError(f"Duplicate timestep indices in {source_desc}.")
    out[idx] = preds_f
    populated[idx] = True


def _load_split_npz(
    path: Path,
    default_indices: np.ndarray,
    out: np.ndarray,
    populated: np.ndarray,
) -> None:
    with np.load(str(path), allow_pickle=False) as npz:
        if "preds" not in npz:
            raise KeyError(f"Missing 'preds' array in {path}; found keys {list(npz.keys())}.")
        preds = np.asarray(npz["preds"], dtype=np.float64)
        if "indices" in npz:
            idx = np.asarray(npz["indices"], dtype=np.int64).reshape(-1)
        elif len(preds) == len(default_indices):
            idx = np.asarray(default_indices, dtype=np.int64)
        else:
            raise ValueError(
                f"Cannot infer indices for {path}: preds length {len(preds)} != "
                f"split length {len(default_indices)} and no 'indices' key present."
            )
        _scatter_preds(out, populated, preds, idx, str(path))


def validate_video_list_seen_contract(
    video_list: Sequence[int],
    n_seen_cameras: int = 3,
) -> Tuple[List[int], List[int], List[int]]:
    """Validate that visible cameras strictly equal Protocol B's 3V seen set ``{3, 5, 4}``.

    Returns ``(normalized_video_list, seen_cameras, seen_zone_indices)``.
    """
    cams = [int(c) for c in video_list]
    expected_seen = set(c + 1 for c in SEEN_ZONE_INDICES)  # {3, 4, 5}
    if int(n_seen_cameras) != len(expected_seen):
        raise ValueError(
            f"Expected n_seen_cameras == {len(expected_seen)} for Protocol B 3V setup, "
            f"got {n_seen_cameras}."
        )
    if len(cams) < len(expected_seen):
        raise ValueError(
            f"video_list must contain at least {len(expected_seen)} cameras, got {cams}."
        )
    seen_cams = cams[: len(expected_seen)]
    if len(set(seen_cams)) != len(expected_seen) or set(seen_cams) != expected_seen:
        raise ValueError(
            f"Invalid visible cameras {seen_cams} in video_list={cams}: Protocol B 3V "
            f"requires visible cameras strictly equal to {sorted(expected_seen)} "
            "(unseen cameras 1 and 2 are forbidden)."
        )
    if len(cams) not in (3, 5):
        raise ValueError(
            f"video_list must have length 3 or 5, got length {len(cams)} ({cams})."
        )
    if len(cams) == 5 and set(cams[3:]) != {1, 2}:
        raise ValueError(
            f"Invalid unseen cameras {cams[3:]} in video_list={cams}; expected {{1, 2}}."
        )
    seen_zone_indices = [c - 1 for c in seen_cams]
    return cams, seen_cams, seen_zone_indices


def load_predictions_array(
    path: Union[str, Path],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    required_cols: Sequence[int] = (0, 1, 2, 3, 4),
    required_splits: Sequence[str] = ("train", "val", "test"),
) -> np.ndarray:
    """Load per-second 5-zone predictions into a ``(2280, 5)`` float64 array.

    Supported formats:
      1. Directory containing ``{split}.npz`` for every split in ``required_splits``
         (e.g. ``train/val/test.npz`` for B0, or ``val.npz`` + ``test.npz`` only for
         explicit ``--video-preds-npz`` matching ``scripts/eval_offline.py`` outputs).
      2. Single ``.npz`` containing ``{split}_preds`` for every split in ``required_splits``
         (with optional ``{split}_indices``).
      3. Single ``.npz`` containing ``preds`` and optional ``indices``
         (full ``(2280, 5)`` or indexed subset covering ``required_splits``).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Predictions path not found: {p}")

    split_idx_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
    req_splits = tuple(str(s) for s in required_splits)
    if not req_splits:
        raise ValueError("required_splits must be non-empty.")
    for s in req_splits:
        if s not in split_idx_map:
            raise ValueError(
                f"Invalid split {s!r} in required_splits; expected subset of ('train', 'val', 'test')."
            )

    out = np.full((TOTAL_TIMESTEPS, 5), np.nan, dtype=np.float64)
    populated = np.zeros(TOTAL_TIMESTEPS, dtype=bool)

    if p.is_dir():
        for name in req_splits:
            sp = p / f"{name}.npz"
            default_idx = split_idx_map[name]
            if not sp.exists():
                raise FileNotFoundError(
                    f"Missing '{name}.npz' inside predictions directory {p}."
                )
            _load_split_npz(sp, default_idx, out, populated)
    else:
        with np.load(str(p), allow_pickle=False) as npz:
            keys = set(npz.keys())
            req_pred_keys = {f"{s}_preds" for s in req_splits}
            if req_pred_keys.issubset(keys):
                for name in req_splits:
                    default_idx = split_idx_map[name]
                    preds = np.asarray(npz[f"{name}_preds"], dtype=np.float64)
                    idx_key = f"{name}_indices"
                    if idx_key in keys:
                        idx = np.asarray(npz[idx_key], dtype=np.int64).reshape(-1)
                    elif len(preds) == len(default_idx):
                        idx = np.asarray(default_idx, dtype=np.int64)
                    else:
                        raise ValueError(
                            f"Length mismatch for '{name}_preds' ({len(preds)}) without "
                            f"'{idx_key}' in {p} (expected {len(default_idx)})."
                        )
                    _scatter_preds(out, populated, preds, idx, f"{p}:{name}_preds")
            elif "preds" in keys:
                preds = np.asarray(npz["preds"], dtype=np.float64)
                if "indices" in keys:
                    idx = np.asarray(npz["indices"], dtype=np.int64).reshape(-1)
                elif preds.shape == (TOTAL_TIMESTEPS, 5):
                    idx = np.arange(TOTAL_TIMESTEPS, dtype=np.int64)
                else:
                    raise ValueError(
                        f"Expected 'indices' key alongside subset 'preds' of shape {preds.shape} in {p}."
                    )
                _scatter_preds(out, populated, preds, idx, f"{p}:preds")
            else:
                raise KeyError(
                    f"Unsupported prediction NPZ schema in {p}; found keys {sorted(keys)}."
                )

    all_required_idx = np.concatenate([split_idx_map[s] for s in req_splits])
    missing = all_required_idx[~populated[all_required_idx]]
    if len(missing) > 0:
        raise ValueError(
            f"Predictions in {p} are missing {len(missing)} required Protocol B "
            f"timesteps for splits {list(req_splits)} (first few: {missing[:10].tolist()})."
        )
    cols = list(required_cols)
    if not np.all(np.isfinite(out[all_required_idx][:, cols])):
        raise ValueError(
            f"Non-finite values found in required columns {cols} of predictions {p} "
            f"for splits {list(req_splits)}."
        )
    return out


def _compute_fg_fraction_per_frame(frames: np.ndarray) -> np.ndarray:
    """Compute per-timestep fraction of non-zero foreground pixels."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        # (T, H, W)
        fg = np.abs(arr) > 0
        return fg.reshape(arr.shape[0], -1).mean(axis=1).astype(np.float64)
    if arr.ndim == 4:
        # (T, C, H, W) or (T, H, W, C): detect channel axis of size <= 4
        if arr.shape[1] <= 4 and arr.shape[2] > 4 and arr.shape[3] > 4:
            fg = np.any(np.abs(arr) > 0, axis=1)
        elif arr.shape[3] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
            fg = np.any(np.abs(arr) > 0, axis=3)
        else:
            fg = np.abs(arr) > 0
        return fg.reshape(arr.shape[0], -1).mean(axis=1).astype(np.float64)
    if arr.ndim == 2:
        fg = np.abs(arr) > 0
        return fg.mean(axis=1).astype(np.float64)
    raise ValueError(f"Unsupported video mask/frame array shape: {arr.shape}")


def _resolve_index_mat_for_video_dir(
    video_dir: Path, index_path: Optional[Union[str, Path]]
) -> Path:
    if index_path is not None:
        p = Path(index_path)
        if not p.exists():
            raise FileNotFoundError(f"Index MAT file not found: {p}")
        return p
    for candidate in (
        video_dir / "trainidx15rand.mat",
        video_dir.parent / "trainidx15rand.mat",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Cannot reconstruct *_train.pt / *_test.pt videos from {video_dir} without "
        "an index file (pass --index-path pointing to trainidx15rand.mat)."
    )


_ALLOWED_FG_PREFIXES: Tuple[str, ...] = ("fgm", "fg")
_REJECTED_RGB_PREFIXES: Tuple[str, ...] = ("orig", "roi", "crop")


def _is_foreground_mask_dir(video_dir: Path) -> bool:
    name_l = video_dir.name.lower()
    return any(tok in name_l for tok in ("foregroundmask", "foreground_mask", "fgmask", "fg_mask"))


def _find_video_prefix_in_dir(video_dir: Path, cam_id: int) -> Tuple[str, str]:
    """Return ``(mode, target)`` for genuine foreground mask files of ``cam_id``.

    Only ``fgm`` / ``fg`` foreground mask prefixes (or non-RGB ``video{cam_id}`` files
    inside an explicitly named foreground-mask directory such as ``5-foregroundmask``)
    are accepted. Raw RGB video prefixes (``orig``, ``roi``, ``crop``) are rejected
    with a ``ValueError`` so nonzero RGB pixels are never mistaken for foreground masks.
    """
    for prefix in _ALLOWED_FG_PREFIXES:
        split_tr = video_dir / f"{prefix}_video{cam_id}_80x160_train.pt"
        split_te = video_dir / f"{prefix}_video{cam_id}_80x160_test.pt"
        if split_tr.exists() and split_te.exists():
            return "split_pt", prefix
        for ext, mode in ((".pt", "full_pt"), (".npy", "full_npy")):
            matches = sorted(video_dir.glob(f"{prefix}_video{cam_id}*{ext}"))
            matches = [
                m
                for m in matches
                if not m.name.endswith("_train.pt") and not m.name.endswith("_test.pt")
            ]
            if matches:
                return mode, str(matches[0])

    if _is_foreground_mask_dir(video_dir):
        for ext, mode in ((".pt", "full_pt"), (".npy", "full_npy")):
            matches = sorted(video_dir.glob(f"video{cam_id}*{ext}"))
            matches = [
                m
                for m in matches
                if not m.name.endswith("_train.pt")
                and not m.name.endswith("_test.pt")
                and not any(m.name.startswith(f"{bad}_") for bad in _REJECTED_RGB_PREFIXES)
            ]
            if matches:
                return mode, str(matches[0])

    raw_rgb_found: List[str] = []
    for bad_prefix in _REJECTED_RGB_PREFIXES:
        raw_rgb_found.extend(m.name for m in sorted(video_dir.glob(f"{bad_prefix}_video{cam_id}*")))
    if raw_rgb_found:
        raise ValueError(
            f"Refusing to compute foreground pixel fractions from raw RGB video files "
            f"for camera {cam_id} in {video_dir}: found {raw_rgb_found}. "
            f"Provide genuine foreground mask files ({_ALLOWED_FG_PREFIXES}) or precomputed "
            "(2280, 3) .npy/.npz foreground fractions."
        )

    raise FileNotFoundError(
        f"Could not find foreground mask files ({_ALLOWED_FG_PREFIXES}) for camera "
        f"{cam_id} in {video_dir}."
    )


def load_video_features(
    path: Union[str, Path],
    video_list: Sequence[int] = DEFAULT_VIDEO_LIST,
    n_seen_cameras: int = 3,
    index_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Load 3-camera visible foreground pixel fractions shaped ``(2280, 3)`` in float64.

    Supports:
      - ``.npy`` array of shape ``(2280, 3)``.
      - ``.npz`` archive with key ``features``, ``video_features``, ``fg_frac``,
        ``fg_fractions``, or a single array of shape ``(2280, 3)``.
      - Directory containing genuine foreground mask files (``fgm`` / ``fg`` prefixes,
        never raw RGB ``orig`` / ``roi`` / ``crop`` frames) for visible cameras ``{3, 5, 4}``.
    """
    import torch

    _, seen_cams, _ = validate_video_list_seen_contract(
        video_list, n_seen_cameras=n_seen_cameras
    )

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video features path not found: {p}")

    if p.is_dir():
        cols: List[np.ndarray] = []
        cached_indices: Optional[Tuple[np.ndarray, np.ndarray]] = None
        for cam_id in seen_cams:
            mode, target = _find_video_prefix_in_dir(p, cam_id)
            if mode == "split_pt":
                if cached_indices is None:
                    idx_file = _resolve_index_mat_for_video_dir(p, index_path)
                    cached_indices = load_split_indices(str(idx_file))
                tr_idx_leg, te_idx_leg = cached_indices
                full_vid = reconstruct_full_video(
                    str(p), target, cam_id, tr_idx_leg, te_idx_leg
                )
            elif mode == "full_pt":
                full_vid = np.asarray(
                    torch.load(target, map_location="cpu", weights_only=False)
                )
            else:
                full_vid = np.load(target)
            if full_vid.shape[0] != TOTAL_TIMESTEPS:
                raise ValueError(
                    f"Expected {TOTAL_TIMESTEPS} frames for camera {cam_id}, got {full_vid.shape}."
                )
            cols.append(_compute_fg_fraction_per_frame(full_vid))
        feats = np.stack(cols, axis=1).astype(np.float64)
    elif p.suffix.lower() == ".npy":
        feats = np.asarray(np.load(str(p)), dtype=np.float64)
    elif p.suffix.lower() == ".npz":
        with np.load(str(p), allow_pickle=False) as npz:
            arr = None
            for k in ("features", "video_features", "fg_frac", "fg_fractions"):
                if k in npz:
                    arr = np.asarray(npz[k], dtype=np.float64)
                    break
            if arr is None:
                keys = list(npz.keys())
                if len(keys) == 1:
                    arr = np.asarray(npz[keys[0]], dtype=np.float64)
                else:
                    raise KeyError(
                        f"Could not identify video feature array in {p}; keys={keys}."
                    )
            feats = arr
    else:
        raise ValueError(
            f"Unsupported video features path {p}; expected .npy, .npz, or directory."
        )

    if feats.ndim != 2 or feats.shape != (TOTAL_TIMESTEPS, n_seen_cameras):
        raise ValueError(
            f"Expected video features with shape ({TOTAL_TIMESTEPS}, {n_seen_cameras}), "
            f"got {feats.shape} from {p}."
        )
    if not np.all(np.isfinite(feats)):
        raise ValueError(f"Non-finite values found in video features {p}.")
    return feats.copy()


def _align_wifi_to_grid28(arr: np.ndarray, is_h5: bool, source: Union[str, Path]) -> np.ndarray:
    """Align raw WiFi array to ``(2280, 28)`` float64 via ``20x20`` block sum when 140x80."""
    raw = np.asarray(arr)
    if raw.ndim == 4:
        if raw.shape == (TOTAL_TIMESTEPS, 1, WIFI_RAW_H, WIFI_RAW_W):
            raw = raw[:, 0, :, :]
        elif is_h5 and raw.shape == (WIFI_RAW_W, WIFI_RAW_H, 1, TOTAL_TIMESTEPS):
            raw = np.transpose(raw)[:, 0, :, :]
        else:
            raise ValueError(f"Unsupported 4D WiFi map shape {raw.shape} in {source}.")

    if raw.ndim == 3:
        if raw.shape == (TOTAL_TIMESTEPS, WIFI_RAW_H, WIFI_RAW_W):
            maps = raw
        elif raw.shape == (WIFI_RAW_W, WIFI_RAW_H, TOTAL_TIMESTEPS):
            # MATLAB HDF5 column-major order matching load_wifi_array
            maps = np.transpose(raw)
        elif raw.shape == (WIFI_RAW_H, WIFI_RAW_W, TOTAL_TIMESTEPS):
            maps = np.transpose(raw, (2, 0, 1))
        elif raw.shape == (TOTAL_TIMESTEPS, WIFI_GRID_H, WIFI_GRID_W):
            return raw.astype(np.float64).reshape(TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM)
        elif raw.shape == (WIFI_GRID_W, WIFI_GRID_H, TOTAL_TIMESTEPS):
            return (
                np.transpose(raw)
                .astype(np.float64)
                .reshape(TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM)
            )
        elif raw.shape == (WIFI_GRID_H, WIFI_GRID_W, TOTAL_TIMESTEPS):
            return (
                np.transpose(raw, (2, 0, 1))
                .astype(np.float64)
                .reshape(TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM)
            )
        else:
            raise ValueError(f"Unsupported 3D WiFi map shape {raw.shape} in {source}.")

        maps_f = maps.astype(np.float64)
        pooled = maps_f.reshape(
            TOTAL_TIMESTEPS,
            WIFI_GRID_H,
            WIFI_BLOCK_SIZE,
            WIFI_GRID_W,
            WIFI_BLOCK_SIZE,
        ).sum(axis=(2, 4))
        return pooled.reshape(TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM)

    if raw.ndim == 2:
        if raw.shape == (TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM):
            return raw.astype(np.float64).copy()
        if raw.shape == (WIFI_SPATIAL_DIM, TOTAL_TIMESTEPS):
            return np.transpose(raw).astype(np.float64).copy()
        raise ValueError(f"Unsupported 2D WiFi array shape {raw.shape} in {source}.")

    raise ValueError(f"Unsupported WiFi array ndim={raw.ndim} shape={raw.shape} in {source}.")


def normalize_wifi_spatial(grid_28: np.ndarray, eps: float = NORM_EPS) -> np.ndarray:
    """Divide out per-second total WiFi mass: ``g(t) / (max(sum(g(t)), 0) + eps)``."""
    g = np.asarray(grid_28, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != WIFI_SPATIAL_DIM:
        raise ValueError(f"Expected WiFi grid shaped (N, {WIFI_SPATIAL_DIM}), got {g.shape}.")
    row_sum = g.sum(axis=1, keepdims=True)
    denom = np.maximum(row_sum, 0.0) + float(eps)
    out = g / denom
    return out


def load_wifi_spatial_features(
    path: Union[str, Path],
    eps: float = NORM_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load WiFi density maps and return ``(grid_28, norm_grid_28)`` shaped ``(2280, 28)``.

    Supports ``.mat`` (scipy or HDF5 v7.3), ``.npz``, and ``.npy`` files containing
    ``(2280, 140, 80)``, ``(2280, 1, 140, 80)``, ``(2280, 7, 4)``, or ``(2280, 28)``
    (plus MATLAB column-major transposed equivalents).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"WiFi map file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".mat":
        candidate_keys = (
            "des_maps",
            "des_map",
            "wifilocounts",
            "wifi_counts",
            "wifi_map",
            "wifi_maps",
            "maps",
            "data",
        )
        raw, _, is_h5 = _load_mat_dict_or_h5_dataset(
            p, candidate_keys=candidate_keys, allow_single_fallback=True
        )
    elif suffix == ".npy":
        raw = np.load(str(p))
        is_h5 = False
    elif suffix == ".npz":
        candidate_keys = (
            "des_maps",
            "des_map",
            "wifi",
            "wifi_map",
            "wifi_maps",
            "wifi_grid",
            "features",
            "data",
        )
        with np.load(str(p), allow_pickle=False) as npz:
            raw = None
            for k in candidate_keys:
                if k in npz:
                    raw = np.asarray(npz[k])
                    break
            if raw is None:
                keys = list(npz.keys())
                if len(keys) == 1:
                    raw = np.asarray(npz[keys[0]])
                else:
                    raise KeyError(
                        f"Could not identify WiFi array in {p}; available keys: {keys}."
                    )
        is_h5 = False
    else:
        raise ValueError(f"Unsupported WiFi file extension for {p}; expected .mat, .npz, or .npy.")

    grid_28 = _align_wifi_to_grid28(raw, is_h5=is_h5, source=p)
    if not np.all(np.isfinite(grid_28)):
        raise ValueError(f"Non-finite values found in WiFi grid loaded from {p}.")
    norm_28 = normalize_wifi_spatial(grid_28, eps=eps)
    if not np.all(np.isfinite(norm_28)):
        raise ValueError(f"Non-finite values produced after normalizing WiFi grid from {p}.")
    return grid_28, norm_28


# ---------------------------------------------------------------------------
# Standardization & Linear + Sigmoid share model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainScaler:
    """Feature standardizer fit strictly on training indices."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x_train: np.ndarray, std_floor: float = STD_FLOOR) -> "TrainScaler":
        x_tr = np.asarray(x_train, dtype=np.float64)
        if x_tr.ndim != 2 or x_tr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D x_train, got shape {x_tr.shape}.")
        mean = x_tr.mean(axis=0)
        std = x_tr.std(axis=0)
        std = np.where(std < std_floor, 1.0, std)
        return cls(mean=mean.copy(), std=std.copy())

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _logit_clipped(p: float, eps: float = 1e-4) -> float:
    p_c = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p_c / (1.0 - p_c)))


@dataclass(frozen=True)
class LinearSigmoidShareModel:
    """Single-layer Linear + Sigmoid share model with train-only scaler."""

    weights: np.ndarray
    bias: float
    scaler: TrainScaler
    reg: float
    loss_type: str
    weight_mode: str
    converged: bool
    train_loss: float
    val_d: float

    def predict_share(self, x_raw: np.ndarray) -> np.ndarray:
        x_std = self.scaler.transform(x_raw)
        logits = x_std @ self.weights + self.bias
        return sigmoid(logits)

    def predict_counts(self, x_raw: np.ndarray, h_mass: np.ndarray, frozen_seen: np.ndarray) -> np.ndarray:
        p = self.predict_share(x_raw)
        return assemble_5zone_predictions(p, h_mass, frozen_seen)


def compute_mass_and_orig_b0_split(
    b0_preds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute frozen ``H(t) = max(S1 + S2, 0)`` and lossless ``orig_b0_split`` counts.

    Returns ``(h_mass, orig_s1, orig_s2, clamped_mask)``.
    When ``b0_S1 + b0_S2 >= 0``, ``orig_b0_split`` retains exact ``(b0_S1, b0_S2)``
    so ``orig_s1 + orig_s2 == H(t)``. When ``b0_S1 + b0_S2 < 0``, both are set to ``0.0``
    so conservation holds everywhere and ``clamped_mask`` flags those timesteps.
    """
    raw_s1 = np.asarray(b0_preds[:, 0], dtype=np.float64)
    raw_s2 = np.asarray(b0_preds[:, 1], dtype=np.float64)
    raw_sum = raw_s1 + raw_s2
    clamped_mask = raw_sum < 0.0
    h_mass = np.maximum(raw_sum, 0.0)
    orig_s1 = np.where(clamped_mask, 0.0, raw_s1)
    orig_s2 = np.where(clamped_mask, 0.0, raw_s2)
    return h_mass, orig_s1, orig_s2, clamped_mask


def assemble_5zone_predictions(
    share_s1: np.ndarray,
    h_mass: np.ndarray,
    frozen_seen: np.ndarray,
) -> np.ndarray:
    """Assemble ``(N, 5)`` predictions from S1 share, frozen mass ``H(t)``, and visible zones."""
    p = np.asarray(share_s1, dtype=np.float64)
    h = np.asarray(h_mass, dtype=np.float64)
    seen = np.asarray(frozen_seen, dtype=np.float64)
    if seen.ndim != 2 or seen.shape[1] != 3:
        raise ValueError(f"Expected frozen_seen shaped (N, 3), got {seen.shape}.")
    out = np.empty((len(h), 5), dtype=np.float64)
    s1 = p * h
    s2 = h - s1
    out[:, 0] = s1
    out[:, 1] = s2
    out[:, 2] = seen[:, 0]  # S3
    out[:, 3] = seen[:, 1]  # S4
    out[:, 4] = seen[:, 2]  # S5
    return out


def compute_share_targets(
    gt_counts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(gt_mass, valid_mask, y_share)`` safely excluding zero-mass timesteps."""
    gt_s1 = np.asarray(gt_counts[:, 0], dtype=np.float64)
    gt_s2 = np.asarray(gt_counts[:, 1], dtype=np.float64)
    gt_mass = gt_s1 + gt_s2
    valid_mask = np.isfinite(gt_mass) & (gt_mass > 0.0)
    y_share = np.zeros_like(gt_mass, dtype=np.float64)
    y_share[valid_mask] = gt_s1[valid_mask] / gt_mass[valid_mask]
    return gt_mass, valid_mask, y_share


def fit_linear_sigmoid_share(
    x_train_std: np.ndarray,
    y_share: np.ndarray,
    weights: np.ndarray,
    reg: float,
    loss_type: str = "weighted_l1",
    maxiter: int = 3000,
) -> Tuple[np.ndarray, float, bool, float]:
    """Fit single-layer Linear + Sigmoid share model deterministically via L-BFGS-B.

    Bias ``b`` is never regularized; L2 penalty applies solely to weight vector ``W``.
    """
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Invalid loss_type {loss_type!r}; expected one of {VALID_LOSS_TYPES}.")

    x = np.asarray(x_train_std, dtype=np.float64)
    y = np.asarray(y_share, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x_train_std, got {x.shape}.")
    n_samples, n_features = x.shape

    valid = (w > 0.0) & np.isfinite(w) & np.isfinite(y)
    if n_samples == 0 or not np.any(valid):
        return np.zeros(n_features, dtype=np.float64), 0.0, True, 0.0

    x_v = x[valid]
    y_v = y[valid]
    w_v = w[valid]
    w_sum = float(w_v.sum())
    if w_sum <= 0.0:
        return np.zeros(n_features, dtype=np.float64), 0.0, True, 0.0
    w_norm = w_v / w_sum

    mean_y = float(np.sum(w_norm * y_v))
    theta0 = np.zeros(n_features + 1, dtype=np.float64)
    theta0[-1] = _logit_clipped(mean_y)

    reg_f = float(reg)

    if loss_type == "weighted_bce":
        def _obj_bce(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w_vec = theta[:-1]
            b = theta[-1]
            z = x_v @ w_vec + b
            p = sigmoid(z)
            bce = np.logaddexp(0.0, z) - y_v * z
            val = float(np.sum(w_norm * bce) + 0.5 * reg_f * np.dot(w_vec, w_vec))
            dz = w_norm * (p - y_v)
            grad = np.empty_like(theta)
            grad[:-1] = x_v.T @ dz + reg_f * w_vec
            grad[-1] = float(np.sum(dz))
            return val, grad

        res = minimize(
            _obj_bce,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-8},
        )
        return res.x[:-1].copy(), float(res.x[-1]), bool(res.success), float(res.fun)

    # Smooth weighted L1 continuation (eps: 1e-2 -> 1e-6) for reliable deterministic convergence
    def _make_obj_smooth_l1(eps: float):
        eps_sq = eps * eps

        def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w_vec = theta[:-1]
            b = theta[-1]
            z = x_v @ w_vec + b
            p = sigmoid(z)
            diff = p - y_v
            s = np.sqrt(diff * diff + eps_sq)
            val = float(np.sum(w_norm * (s - eps)) + 0.5 * reg_f * np.dot(w_vec, w_vec))
            dp = w_norm * (diff / s)
            dz = dp * p * (1.0 - p)
            grad = np.empty_like(theta)
            grad[:-1] = x_v.T @ dz + reg_f * w_vec
            grad[-1] = float(np.sum(dz))
            return val, grad

        return _obj

    res_stage1 = minimize(
        _make_obj_smooth_l1(1e-2),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max(300, int(maxiter // 3)), "ftol": 1e-11, "gtol": 1e-7},
    )
    res_stage2 = minimize(
        _make_obj_smooth_l1(1e-6),
        res_stage1.x,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-8},
    )
    return (
        res_stage2.x[:-1].copy(),
        float(res_stage2.x[-1]),
        bool(res_stage2.success),
        float(res_stage2.fun),
    )


def compute_control_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    h_mass: np.ndarray,
    baseline_d_orig_b0: Optional[float] = None,
    baseline_d_video_only: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute M22 metrics for one control on a split/stratum."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    h = np.asarray(h_mass, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return {
            "n_samples": 0,
            "D": None,
            "mae_s1": None,
            "mae_s2": None,
            "U": None,
            "total_mae": None,
            "max_conservation_err": None,
            "rel_reduction_vs_orig_b0_pct": None,
            "rel_reduction_vs_video_only_pct": None,
        }

    mae_s1 = float(np.mean(np.abs(p[:, 0] - y[:, 0])))
    mae_s2 = float(np.mean(np.abs(p[:, 1] - y[:, 1])))
    d_val = float(mae_s1 + mae_s2)
    unseen_pred_sum = p[:, 0] + p[:, 1]
    unseen_gt_sum = y[:, 0] + y[:, 1]
    u_val = float(np.mean(np.abs(unseen_pred_sum - unseen_gt_sum)))
    total_mae = float(np.mean(np.abs(p.sum(axis=1) - y.sum(axis=1))))
    max_cons_err = float(np.max(np.abs(unseen_pred_sum - h)))

    rel_b0 = None
    if baseline_d_orig_b0 is not None:
        rel_b0 = (
            float((baseline_d_orig_b0 - d_val) / baseline_d_orig_b0 * 100.0)
            if baseline_d_orig_b0 > 0.0
            else 0.0
        )
    rel_vid = None
    if baseline_d_video_only is not None:
        rel_vid = (
            float((baseline_d_video_only - d_val) / baseline_d_video_only * 100.0)
            if baseline_d_video_only > 0.0
            else 0.0
        )

    return {
        "n_samples": n,
        "D": d_val,
        "mae_s1": mae_s1,
        "mae_s2": mae_s2,
        "U": u_val,
        "total_mae": total_mae,
        "max_conservation_err": max_cons_err,
        "rel_reduction_vs_orig_b0_pct": rel_b0,
        "rel_reduction_vs_video_only_pct": rel_vid,
    }


def _select_and_fit_control(
    x_full: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    gt_counts: np.ndarray,
    h_mass: np.ndarray,
    frozen_seen: np.ndarray,
    reg_grid: Sequence[float],
    loss_type: str,
    weight_mode: str,
) -> Tuple[LinearSigmoidShareModel, List[Dict[str, Any]]]:
    """Fit train scaler strictly on ``tr_idx`` and select ``reg`` strictly on ``va_idx``."""
    scaler = TrainScaler.fit(x_full[tr_idx])
    x_tr_std = scaler.transform(x_full[tr_idx])
    x_va_std = scaler.transform(x_full[va_idx])

    gt_mass_tr, valid_tr, y_share_tr = compute_share_targets(gt_counts[tr_idx])
    if weight_mode == "gt_mass":
        w_tr = np.where(valid_tr, gt_mass_tr, 0.0)
    elif weight_mode == "h_mass":
        w_tr = np.where(valid_tr, h_mass[tr_idx], 0.0)
    else:
        raise ValueError(f"Invalid weight_mode {weight_mode!r}; expected one of {VALID_WEIGHT_MODES}.")

    y_va = gt_counts[va_idx]
    h_va = h_mass[va_idx]

    best_model: Optional[LinearSigmoidShareModel] = None
    reg_trace: List[Dict[str, Any]] = []

    for reg in reg_grid:
        w_vec, b, converged, tr_loss = fit_linear_sigmoid_share(
            x_train_std=x_tr_std,
            y_share=y_share_tr,
            weights=w_tr,
            reg=float(reg),
            loss_type=loss_type,
        )
        p_va = sigmoid(x_va_std @ w_vec + b)
        s1_va = p_va * h_va
        s2_va = h_va - s1_va
        val_d = float(
            np.mean(np.abs(s1_va - y_va[:, 0])) + np.mean(np.abs(s2_va - y_va[:, 1]))
        )
        reg_trace.append(
            {
                "reg": float(reg),
                "val_D": val_d,
                "train_loss": float(tr_loss),
                "converged": bool(converged),
            }
        )
        if best_model is None or val_d < best_model.val_d:
            best_model = LinearSigmoidShareModel(
                weights=w_vec,
                bias=b,
                scaler=scaler,
                reg=float(reg),
                loss_type=loss_type,
                weight_mode=weight_mode,
                converged=converged,
                train_loss=tr_loss,
                val_d=val_d,
            )

    assert best_model is not None
    return best_model, reg_trace


def _compute_stratified_test_analysis(
    test_preds_by_control: Mapping[str, np.ndarray],
    test_targets: np.ndarray,
    test_h_mass: np.ndarray,
) -> Dict[str, Any]:
    gt_unseen_mass = test_targets[:, 0] + test_targets[:, 1]
    mass_err = np.abs(test_h_mass - gt_unseen_mass)
    median_err = float(np.median(mass_err))

    low_mask = mass_err <= median_err
    high_mask = mass_err > median_err

    def _eval_stratum(mask: np.ndarray) -> Dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {
                "n_samples": 0,
                "mean_mass_err": None,
                "controls": {
                    name: compute_control_metrics(
                        np.empty((0, 5)), np.empty((0, 5)), np.empty((0,))
                    )
                    for name in CONTROL_NAMES
                },
            }
        base_b0 = compute_control_metrics(
            test_preds_by_control["orig_b0_split"][mask],
            test_targets[mask],
            test_h_mass[mask],
        )["D"]
        base_vid = compute_control_metrics(
            test_preds_by_control["video_only_share"][mask],
            test_targets[mask],
            test_h_mass[mask],
        )["D"]
        ctrls = {
            name: compute_control_metrics(
                test_preds_by_control[name][mask],
                test_targets[mask],
                test_h_mass[mask],
                baseline_d_orig_b0=base_b0,
                baseline_d_video_only=base_vid,
            )
            for name in CONTROL_NAMES
        }
        return {
            "n_samples": n,
            "mean_mass_err": float(np.mean(mass_err[mask])),
            "controls": ctrls,
        }

    return {
        "criterion": "abs(H(t) - (gt_S1(t) + gt_S2(t)))",
        "median_mass_err": median_err,
        "low_mass_error": _eval_stratum(low_mask),
        "high_mass_error": _eval_stratum(high_mask),
    }


def run_m22_experiment(
    b0_preds: np.ndarray,
    gt_counts: np.ndarray,
    video_features: np.ndarray,
    wifi_norm_features: np.ndarray,
    *,
    video_preds: Optional[np.ndarray] = None,
    video_preds_source: Optional[str] = None,
    loss_type: str = "weighted_l1",
    weight_mode: str = "gt_mass",
    reg_grid: Sequence[float] = DEFAULT_REG_GRID,
    seed: int = 0,
    perturbed_wifi_norm: Optional[Mapping[str, np.ndarray]] = None,
    run_spatial_perm: bool = True,
    n_spatial_perms: int = 5,
    video_list: Sequence[int] = DEFAULT_VIDEO_LIST,
    git_commit: Optional[str] = None,
    input_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, LinearSigmoidShareModel]]:
    """Run the full M22 fixed-mass spatial allocation experiment in memory.

    Returns ``(results_dict, npz_payload, fitted_models)``.
    """
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Invalid loss_type {loss_type!r}; expected one of {VALID_LOSS_TYPES}.")
    if weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(
            f"Invalid weight_mode {weight_mode!r}; expected one of {VALID_WEIGHT_MODES}."
        )
    reg_tuple = parse_reg_grid(reg_grid)
    norm_video_list, seen_cams, seen_zone_indices = validate_video_list_seen_contract(
        video_list, n_seen_cameras=3
    )

    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    min_gap = min(
        assert_min_temporal_gap(tr_idx, va_idx, min_gap=BLOCK_SIZE, pair_name="train vs val"),
        assert_min_temporal_gap(tr_idx, te_idx, min_gap=BLOCK_SIZE, pair_name="train vs test"),
        assert_min_temporal_gap(va_idx, te_idx, min_gap=BLOCK_SIZE, pair_name="val vs test"),
    )

    b0 = np.asarray(b0_preds, dtype=np.float64)
    gt = np.asarray(gt_counts, dtype=np.float64)
    vid_feat = np.asarray(video_features, dtype=np.float64)
    wifi_feat = np.asarray(wifi_norm_features, dtype=np.float64)
    if b0.shape != (TOTAL_TIMESTEPS, 5):
        raise ValueError(f"Expected b0_preds shape ({TOTAL_TIMESTEPS}, 5), got {b0.shape}.")
    if gt.shape != (TOTAL_TIMESTEPS, 5):
        raise ValueError(f"Expected gt_counts shape ({TOTAL_TIMESTEPS}, 5), got {gt.shape}.")
    if vid_feat.shape != (TOTAL_TIMESTEPS, 3):
        raise ValueError(
            f"Expected video_features shape ({TOTAL_TIMESTEPS}, 3), got {vid_feat.shape}."
        )
    if wifi_feat.shape != (TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM):
        raise ValueError(
            f"Expected wifi_norm_features shape ({TOTAL_TIMESTEPS}, {WIFI_SPATIAL_DIM}), "
            f"got {wifi_feat.shape}."
        )

    if video_preds is None:
        frozen_seen_full = b0[:, [2, 3, 4]].copy()
        resolved_video_preds_source = video_preds_source or "b0_preds_fallback"
    else:
        vp = np.asarray(video_preds, dtype=np.float64)
        if vp.shape != (TOTAL_TIMESTEPS, 5):
            raise ValueError(f"Expected video_preds shape ({TOTAL_TIMESTEPS}, 5), got {vp.shape}.")
        frozen_seen_full = vp[:, [2, 3, 4]].copy()
        resolved_video_preds_source = video_preds_source or "explicit_video_preds"

    h_mass, orig_s1, orig_s2, clamped_mask = compute_mass_and_orig_b0_split(b0)

    # Control 1: orig_b0_split
    orig_b0_full = np.empty((TOTAL_TIMESTEPS, 5), dtype=np.float64)
    orig_b0_full[:, 0] = orig_s1
    orig_b0_full[:, 1] = orig_s2
    orig_b0_full[:, 2:5] = frozen_seen_full

    # Control 2: train_const_share (strictly on tr_idx)
    gt_tr_s1_sum = float(gt[tr_idx, 0].sum())
    gt_tr_mass_sum = float((gt[tr_idx, 0] + gt[tr_idx, 1]).sum())
    p_const = float(gt_tr_s1_sum / gt_tr_mass_sum) if gt_tr_mass_sum > 0.0 else 0.5
    const_preds_val = assemble_5zone_predictions(
        np.full(len(va_idx), p_const, dtype=np.float64), h_mass[va_idx], frozen_seen_full[va_idx]
    )
    const_preds_test = assemble_5zone_predictions(
        np.full(len(te_idx), p_const, dtype=np.float64), h_mass[te_idx], frozen_seen_full[te_idx]
    )

    # Controls 3, 4, 5: single-layer Linear + Sigmoid share models
    joint_feat = np.concatenate([vid_feat, wifi_feat], axis=1)
    feature_map = {
        "video_only_share": vid_feat,
        "wifi_only_spatial_share": wifi_feat,
        "video_plus_norm_wifi_share": joint_feat,
    }

    fitted_models: Dict[str, LinearSigmoidShareModel] = {}
    reg_traces: Dict[str, List[Dict[str, Any]]] = {}
    val_preds: Dict[str, np.ndarray] = {
        "orig_b0_split": orig_b0_full[va_idx],
        "train_const_share": const_preds_val,
    }
    test_preds: Dict[str, np.ndarray] = {
        "orig_b0_split": orig_b0_full[te_idx],
        "train_const_share": const_preds_test,
    }

    for ctrl_name in LEARNED_CONTROLS:
        x_full = feature_map[ctrl_name]
        model, trace = _select_and_fit_control(
            x_full=x_full,
            tr_idx=tr_idx,
            va_idx=va_idx,
            gt_counts=gt,
            h_mass=h_mass,
            frozen_seen=frozen_seen_full,
            reg_grid=reg_tuple,
            loss_type=loss_type,
            weight_mode=weight_mode,
        )
        fitted_models[ctrl_name] = model
        reg_traces[ctrl_name] = trace
        val_preds[ctrl_name] = model.predict_counts(
            x_full[va_idx], h_mass[va_idx], frozen_seen_full[va_idx]
        )
        test_preds[ctrl_name] = model.predict_counts(
            x_full[te_idx], h_mass[te_idx], frozen_seen_full[te_idx]
        )

    # Metrics for all 5 controls on val and test
    base_val_b0 = compute_control_metrics(
        val_preds["orig_b0_split"], gt[va_idx], h_mass[va_idx]
    )["D"]
    base_val_vid = compute_control_metrics(
        val_preds["video_only_share"], gt[va_idx], h_mass[va_idx]
    )["D"]
    base_test_b0 = compute_control_metrics(
        test_preds["orig_b0_split"], gt[te_idx], h_mass[te_idx]
    )["D"]
    base_test_vid = compute_control_metrics(
        test_preds["video_only_share"], gt[te_idx], h_mass[te_idx]
    )["D"]

    controls_metrics: Dict[str, Dict[str, Any]] = {}
    for ctrl_name in CONTROL_NAMES:
        controls_metrics[ctrl_name] = {
            "val": compute_control_metrics(
                val_preds[ctrl_name],
                gt[va_idx],
                h_mass[va_idx],
                baseline_d_orig_b0=base_val_b0,
                baseline_d_video_only=base_val_vid,
            ),
            "test": compute_control_metrics(
                test_preds[ctrl_name],
                gt[te_idx],
                h_mass[te_idx],
                baseline_d_orig_b0=base_test_b0,
                baseline_d_video_only=base_test_vid,
            ),
        }

    # Conservation & invariance summary
    val_u_vals = [controls_metrics[c]["val"]["U"] for c in CONTROL_NAMES]
    test_u_vals = [controls_metrics[c]["test"]["U"] for c in CONTROL_NAMES]
    val_tot_vals = [controls_metrics[c]["val"]["total_mae"] for c in CONTROL_NAMES]
    test_tot_vals = [controls_metrics[c]["test"]["total_mae"] for c in CONTROL_NAMES]
    n_clamped_by_split = {
        "train": int(clamped_mask[tr_idx].sum()),
        "val": int(clamped_mask[va_idx].sum()),
        "test": int(clamped_mask[te_idx].sum()),
    }

    # Valid share sample counts
    _, valid_tr_mask, _ = compute_share_targets(gt[tr_idx])
    _, valid_va_mask, _ = compute_share_targets(gt[va_idx])
    _, valid_te_mask, _ = compute_share_targets(gt[te_idx])

    # Stratified test analysis
    stratified_test = _compute_stratified_test_analysis(
        test_preds_by_control=test_preds,
        test_targets=gt[te_idx],
        test_h_mass=h_mass[te_idx],
    )

    # Perturbation sensitivity (strictly frozen H, frozen weights, frozen train scaler)
    perturbations_json: Dict[str, Any] = {"external": {}, "spatial_perm": None}
    pert_npz_extra: Dict[str, np.ndarray] = {}

    if perturbed_wifi_norm:
        for pert_name, pert_wifi_full in perturbed_wifi_norm.items():
            pw = np.asarray(pert_wifi_full, dtype=np.float64)
            if pw.shape != (TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM):
                raise ValueError(
                    f"Perturbed WiFi '{pert_name}' expected shape ({TOTAL_TIMESTEPS}, "
                    f"{WIFI_SPATIAL_DIM}), got {pw.shape}."
                )
            pert_entry: Dict[str, Any] = {}
            pw_te = pw[te_idx]
            for ctrl_name in WIFI_CONTROLS:
                model = fitted_models[ctrl_name]
                x_te_pert = (
                    pw_te
                    if ctrl_name == "wifi_only_spatial_share"
                    else np.concatenate([vid_feat[te_idx], pw_te], axis=1)
                )
                pred_te_pert = model.predict_counts(
                    x_te_pert, h_mass[te_idx], frozen_seen_full[te_idx]
                )
                metrics_pert = compute_control_metrics(
                    pred_te_pert,
                    gt[te_idx],
                    h_mass[te_idx],
                    baseline_d_orig_b0=base_test_b0,
                    baseline_d_video_only=base_test_vid,
                )
                clean_d = controls_metrics[ctrl_name]["test"]["D"]
                delta_d = float(metrics_pert["D"] - clean_d)
                delta_d_pct = (
                    float(delta_d / clean_d * 100.0) if clean_d > 0.0 else 0.0
                )
                pert_entry[ctrl_name] = {
                    **metrics_pert,
                    "clean_D": clean_d,
                    "delta_D": delta_d,
                    "delta_D_pct": delta_d_pct,
                }
                pert_npz_extra[f"pert_ext_{pert_name}_{ctrl_name}"] = pred_te_pert
            perturbations_json["external"][pert_name] = pert_entry

    if run_spatial_perm and n_spatial_perms > 0:
        perm_runs: List[Dict[str, Any]] = []
        agg: Dict[str, Dict[str, List[float]]] = {
            c: {"D": [], "delta_D": [], "delta_D_pct": [], "max_conservation_err": []}
            for c in WIFI_CONTROLS
        }
        wifi_te = wifi_feat[te_idx]
        for k in range(int(n_spatial_perms)):
            perm_seed = int(seed) + k
            rng = np.random.default_rng(perm_seed)
            col_perm = rng.permutation(WIFI_SPATIAL_DIM)
            wifi_te_perm = wifi_te[:, col_perm]
            run_entry: Dict[str, Any] = {"perm_seed": perm_seed, "controls": {}}
            for ctrl_name in WIFI_CONTROLS:
                model = fitted_models[ctrl_name]
                x_te_perm = (
                    wifi_te_perm
                    if ctrl_name == "wifi_only_spatial_share"
                    else np.concatenate([vid_feat[te_idx], wifi_te_perm], axis=1)
                )
                pred_te_perm = model.predict_counts(
                    x_te_perm, h_mass[te_idx], frozen_seen_full[te_idx]
                )
                metrics_perm = compute_control_metrics(
                    pred_te_perm,
                    gt[te_idx],
                    h_mass[te_idx],
                    baseline_d_orig_b0=base_test_b0,
                    baseline_d_video_only=base_test_vid,
                )
                clean_d = controls_metrics[ctrl_name]["test"]["D"]
                delta_d = float(metrics_perm["D"] - clean_d)
                delta_d_pct = (
                    float(delta_d / clean_d * 100.0) if clean_d > 0.0 else 0.0
                )
                run_entry["controls"][ctrl_name] = {
                    **metrics_perm,
                    "clean_D": clean_d,
                    "delta_D": delta_d,
                    "delta_D_pct": delta_d_pct,
                }
                agg[ctrl_name]["D"].append(float(metrics_perm["D"]))
                agg[ctrl_name]["delta_D"].append(delta_d)
                agg[ctrl_name]["delta_D_pct"].append(delta_d_pct)
                agg[ctrl_name]["max_conservation_err"].append(
                    float(metrics_perm["max_conservation_err"])
                )
                if k == 0:
                    pert_npz_extra[f"pert_spatial_perm_0_{ctrl_name}"] = pred_te_perm
            perm_runs.append(run_entry)

        perm_summary: Dict[str, Any] = {}
        for ctrl_name in WIFI_CONTROLS:
            perm_summary[ctrl_name] = {
                "mean_D": float(np.mean(agg[ctrl_name]["D"])),
                "std_D": float(np.std(agg[ctrl_name]["D"])),
                "mean_delta_D": float(np.mean(agg[ctrl_name]["delta_D"])),
                "mean_delta_D_pct": float(np.mean(agg[ctrl_name]["delta_D_pct"])),
                "max_conservation_err": float(np.max(agg[ctrl_name]["max_conservation_err"])),
            }
        perturbations_json["spatial_perm"] = {
            "n_perms": int(n_spatial_perms),
            "base_seed": int(seed),
            "summary": perm_summary,
            "runs": perm_runs,
        }

    model_summaries = {
        ctrl_name: {
            "selected_reg": fitted_models[ctrl_name].reg,
            "val_D": fitted_models[ctrl_name].val_d,
            "train_loss": fitted_models[ctrl_name].train_loss,
            "converged": fitted_models[ctrl_name].converged,
            "n_features": int(len(fitted_models[ctrl_name].weights)),
            "weight_l2_norm": float(np.linalg.norm(fitted_models[ctrl_name].weights)),
            "bias": float(fitted_models[ctrl_name].bias),
            "reg_trace": reg_traces[ctrl_name],
        }
        for ctrl_name in LEARNED_CONTROLS
    }

    results: Dict[str, Any] = {
        "experiment": "m22_fixed_mass",
        "seed": int(seed),
        "split_protocol": SPLIT_PROTOCOL,
        "evaluation_type": EVALUATION_TYPE,
        "git_commit": git_commit if git_commit is not None else get_git_commit(),
        "loss_type": loss_type,
        "weight_mode": weight_mode,
        "reg_grid": [float(r) for r in reg_tuple],
        "video_list": norm_video_list,
        "seen_zone_indices": seen_zone_indices,
        "unseen_zone_indices": list(UNSEEN_ZONE_INDICES),
        "primary_control": "video_plus_norm_wifi_share",
        "video_preds_source": resolved_video_preds_source,
        "inputs": dict(input_metadata or {}),
        "splits": {
            "block_size": BLOCK_SIZE,
            "num_blocks": NUM_BLOCKS,
            "total_timesteps": TOTAL_TIMESTEPS,
            "train_blocks": list(PROTOCOL_B_TRAIN_BLOCKS),
            "val_blocks": list(PROTOCOL_B_VAL_BLOCKS),
            "test_blocks": list(PROTOCOL_B_TEST_BLOCKS),
            "guard_blocks": list(PROTOCOL_B_GUARD_BLOCKS),
            "train_n": int(len(tr_idx)),
            "val_n": int(len(va_idx)),
            "test_n": int(len(te_idx)),
            "min_gap_seconds": int(min_gap),
        },
        "valid_share_counts": {
            "train_total": int(len(tr_idx)),
            "train_valid": int(valid_tr_mask.sum()),
            "train_zero_mass": int((~valid_tr_mask).sum()),
            "val_total": int(len(va_idx)),
            "val_valid": int(valid_va_mask.sum()),
            "val_zero_mass": int((~valid_va_mask).sum()),
            "test_total": int(len(te_idx)),
            "test_valid": int(valid_te_mask.sum()),
            "test_zero_mass": int((~valid_te_mask).sum()),
        },
        "conservation": {
            "n_clamped_negative_mass_total": int(clamped_mask.sum()),
            "n_clamped_negative_mass_by_split": n_clamped_by_split,
            "val_max_conservation_err": float(
                max(controls_metrics[c]["val"]["max_conservation_err"] for c in CONTROL_NAMES)
            ),
            "test_max_conservation_err": float(
                max(controls_metrics[c]["test"]["max_conservation_err"] for c in CONTROL_NAMES)
            ),
            "val_u_variance": float(np.var(val_u_vals)),
            "test_u_variance": float(np.var(test_u_vals)),
            "val_total_mae_variance": float(np.var(val_tot_vals)),
            "test_total_mae_variance": float(np.var(test_tot_vals)),
        },
        "train_const_share": {
            "p_const": p_const,
            "gt_s1_train_sum": gt_tr_s1_sum,
            "gt_unseen_mass_train_sum": gt_tr_mass_sum,
        },
        "selected_reg": {c: fitted_models[c].reg for c in LEARNED_CONTROLS},
        "model_summaries": model_summaries,
        "controls": controls_metrics,
        "stratified_test": stratified_test,
        "perturbations": perturbations_json,
    }

    npz_payload: Dict[str, Any] = {
        "preds": test_preds["video_plus_norm_wifi_share"],
        "targets": gt[te_idx],
        "gt_total_raw": gt[te_idx].sum(axis=1),
        "indices": te_idx.astype(np.int64),
        "h_mass": h_mass[te_idx],
        "seen_cameras": np.asarray(seen_cams, dtype=np.int64),
        "unseen_indices": np.asarray(list(UNSEEN_ZONE_INDICES), dtype=np.int64),
        "primary_control": np.asarray("video_plus_norm_wifi_share"),
        "val_indices": va_idx.astype(np.int64),
        "val_targets": gt[va_idx],
        "val_h_mass": h_mass[va_idx],
    }
    for ctrl_name in CONTROL_NAMES:
        npz_payload[f"preds_{ctrl_name}"] = test_preds[ctrl_name]
        npz_payload[f"val_preds_{ctrl_name}"] = val_preds[ctrl_name]
    npz_payload.update(pert_npz_extra)

    return results, npz_payload, fitted_models


def save_m22_artifacts(
    output_dir: Union[str, Path],
    results: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
) -> Tuple[Path, Path]:
    """Write ``m22_results.json`` and ``m22_preds.npz`` into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "m22_results.json"
    npz_path = out / "m22_preds.npz"
    json_path.write_text(json.dumps(results, indent=2, sort_keys=False), encoding="utf-8")
    np.savez(str(npz_path), **npz_payload)
    return json_path, npz_path
