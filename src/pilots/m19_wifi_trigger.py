"""M19 / A_7: 1s WiFi spatial-change triggered fixed-quota 3-camera upload replay.

Pure CPU, zero-training offline evaluation strictly aligned with Protocol B
(``contiguous_guard``) and zero-leakage validation threshold locking.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import scipy.io as scio

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    PROTOCOL_B_GUARD_BLOCKS,
    PROTOCOL_B_TEST_BLOCKS,
    PROTOCOL_B_TRAIN_BLOCKS,
    PROTOCOL_B_VAL_BLOCKS,
    TOTAL_TIMESTEPS,
    get_protocol_b_splits,
)

SPLIT_PROTOCOL = "contiguous_guard"
WIFI_HEIGHT = 140
WIFI_WIDTH = 80
GRID_ROWS = 7
GRID_COLS = 4
GRID_CELL_H = WIFI_HEIGHT // GRID_ROWS  # 20
GRID_CELL_W = WIFI_WIDTH // GRID_COLS  # 20

# Canonical zone ordering: S1..S5 -> indices 0..4
VIDEO_LIST_DEFAULT: Tuple[int, ...] = (3, 5, 4, 2, 1)
SEEN_CAMERAS_VIDEO_LIST_ORDER: Tuple[int, ...] = (3, 5, 4)
VISIBLE_ZONE_ORDER: Tuple[int, ...] = (3, 4, 5)  # S3, S4, S5
VISIBLE_ZONE_INDICES: Tuple[int, ...] = (2, 3, 4)  # 0-based cols for S3, S4, S5
UNSEEN_ZONE_INDICES: Tuple[int, ...] = (0, 1)  # 0-based cols for S1, S2

STRATEGIES: Tuple[str, ...] = (
    "spatial_l1_trigger",
    "wifi_total_trigger",
    "uniform",
    "random",
)

GATE_CRITERIA: Dict[str, Any] = {
    "unseen_max_abs_diff_tol": 1e-8,
    "exact_quota_required": True,
    "green_min_improv_vs_uniform_pct": 2.0,
    "green_min_improv_vs_wifi_total_pct": 1.0,
    "yellow_min_improv_vs_uniform_pct": 0.0,
    "yellow_min_improv_vs_wifi_total_pct": 0.0,
}


@dataclass(frozen=True)
class ReplayBlock:
    """One strictly contiguous complete evaluation block."""

    block_id: int
    offset: int
    segment_id: int
    indices: np.ndarray  # shape (block_len,), int64, strictly consecutive


@dataclass
class StrategyTrace:
    """Full row-aligned replay trace for one strategy across a list of blocks."""

    strategy: str
    preds: np.ndarray  # (N, 5) float64
    targets: np.ndarray  # (N, 5) float64
    gt_total_raw: np.ndarray  # (N,) float64
    b0_preds: np.ndarray  # (N, 5) float64
    indices: np.ndarray  # (N,) int64
    offsets_per_row: np.ndarray  # (N,) int64
    block_ids_per_row: np.ndarray  # (N,) int64
    upload_mask: np.ndarray  # (N,) bool
    staleness: np.ndarray  # (N,) int64
    block_indices: np.ndarray  # (B, L) int64
    block_offsets: np.ndarray  # (B,) int64
    block_masks: np.ndarray  # (B, L) bool
    block_staleness: np.ndarray  # (B, L) int64


# ---------------------------------------------------------------------------
# Metadata & Protocol B segment helpers
# ---------------------------------------------------------------------------
def get_git_commit(cwd: Optional[Union[str, Path]] = None) -> str:
    """Return current git HEAD SHA or ``'unknown'`` if git metadata is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_contiguous_segments(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Split sorted unique integer indices into half-open contiguous segments ``[start, end)``."""
    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("indices must be a non-empty 1D sequence.")
    if not np.all(arr[:-1] < arr[1:]):
        raise ValueError("indices must be strictly increasing without duplicates.")
    breaks = np.where(arr[1:] != arr[:-1] + 1)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(arr)]))
    return [(int(arr[s]), int(arr[e - 1]) + 1) for s, e in zip(starts, ends)]


def get_protocol_b_segments() -> Dict[str, List[Tuple[int, int]]]:
    """Return Protocol B contiguous ``[start, end)`` segments for train/val/test."""
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    return {
        "train": get_contiguous_segments(tr_idx),
        "val": get_contiguous_segments(va_idx),
        "test": get_contiguous_segments(te_idx),
    }


def partition_complete_blocks(
    segments: Sequence[Tuple[int, int]],
    block_len: int = 60,
    offsets: Sequence[int] = (0, 20, 40),
) -> List[ReplayBlock]:
    """Slice non-overlapping complete blocks inside each segment without crossing gaps."""
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    if len(offsets) == 0:
        raise ValueError("offsets must be non-empty.")

    blocks: List[ReplayBlock] = []
    block_id = 0
    for offset_raw in offsets:
        offset = int(offset_raw)
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        for seg_id, (seg_start, seg_end) in enumerate(segments):
            if seg_end <= seg_start:
                raise ValueError(f"Invalid segment ({seg_start}, {seg_end})")
            start = seg_start + offset
            while start + block_len <= seg_end:
                idx = np.arange(start, start + block_len, dtype=np.int64)
                blocks.append(
                    ReplayBlock(
                        block_id=block_id,
                        offset=offset,
                        segment_id=seg_id,
                        indices=idx,
                    )
                )
                block_id += 1
                start += block_len
    return blocks


def parse_offsets(offsets: Union[str, Sequence[int]]) -> List[int]:
    """Parse comma-separated offset string or integer sequence into a validated list."""
    if isinstance(offsets, str):
        parts = [p.strip() for p in offsets.split(",") if p.strip() != ""]
        if not parts:
            raise ValueError(f"Empty offsets string: {offsets!r}")
        parsed = [int(p) for p in parts]
    else:
        parsed = [int(x) for x in offsets]
    if not parsed:
        raise ValueError("offsets must contain at least one integer.")
    if any(x < 0 for x in parsed):
        raise ValueError(f"offsets must be non-negative, got {parsed}")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate offsets are not allowed: {parsed}")
    return parsed


# ---------------------------------------------------------------------------
# MAT / HDF5 loaders
# ---------------------------------------------------------------------------
def _select_hdf5_dataset(h5_file: h5py.File, preferred_keys: Sequence[str], label: str) -> np.ndarray:
    for key in preferred_keys:
        if key in h5_file and isinstance(h5_file[key], h5py.Dataset):
            return np.asarray(h5_file[key])

    candidates: List[str] = []

    def _visitor(name: str, obj: Any) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        top = name.split("/")[0]
        if top.startswith("#") or top.startswith("__"):
            return
        candidates.append(name)

    h5_file.visititems(_visitor)
    if len(candidates) == 1:
        return np.asarray(h5_file[candidates[0]])
    raise ValueError(
        f"Unable to unambiguously select {label} dataset in HDF5 file. "
        f"Preferred keys {list(preferred_keys)} not found; candidates={candidates}."
    )


def _select_scipy_mat_array(mat: Dict[str, Any], preferred_keys: Sequence[str], label: str) -> np.ndarray:
    for key in preferred_keys:
        if key in mat:
            return np.asarray(mat[key])
    candidates = [k for k in mat.keys() if not k.startswith("__")]
    if len(candidates) == 1:
        return np.asarray(mat[candidates[0]])
    raise ValueError(
        f"Unable to unambiguously select {label} variable in MAT file. "
        f"Preferred keys {list(preferred_keys)} not found; candidates={candidates}."
    )


def normalize_wifi_bs1_shape(
    raw: np.ndarray,
    expected_timesteps: int = TOTAL_TIMESTEPS,
    expected_h: int = WIFI_HEIGHT,
    expected_w: int = WIFI_WIDTH,
) -> np.ndarray:
    """Deterministically normalize WiFi density map array to ``(T, H, W)`` float32."""
    arr = np.asarray(raw)
    if arr.ndim == 4:
        singleton_axes = [ax for ax, size in enumerate(arr.shape) if size == 1]
        if len(singleton_axes) == 1:
            arr = np.squeeze(arr, axis=singleton_axes[0])
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D WiFi array (or 4D with one singleton channel axis) alignable to "
            f"({expected_timesteps}, {expected_h}, {expected_w}), got shape {raw.shape}."
        )
    target = (expected_timesteps, expected_h, expected_w)
    if len(set(target)) != 3:
        raise ValueError(f"Expected distinct target axes for unambiguous alignment, got {target}.")
    if sorted(arr.shape) != sorted(target):
        raise ValueError(
            f"WiFi array shape {arr.shape} cannot be aligned to "
            f"({expected_timesteps}, {expected_h}, {expected_w})."
        )
    perm = tuple(arr.shape.index(dim) for dim in target)
    aligned = np.transpose(arr, perm)
    aligned_f32 = np.ascontiguousarray(aligned, dtype=np.float32)
    if not np.isfinite(aligned_f32).all():
        raise ValueError("WiFi bs1 array contains non-finite values (NaN or Inf).")
    return aligned_f32


def load_wifi_bs1(
    wifi_path: Union[str, Path],
    expected_timesteps: int = TOTAL_TIMESTEPS,
    expected_h: int = WIFI_HEIGHT,
    expected_w: int = WIFI_WIDTH,
) -> np.ndarray:
    """Load 1-second WiFi density map from either HDF5/v7.3 or scipy ``.mat``.

    Returns float32 array normalized to ``(2280, 140, 80)``.
    """
    path = Path(wifi_path)
    if not path.is_file():
        raise FileNotFoundError(f"WiFi bs1 file not found: {path}")

    if h5py.is_hdf5(str(path)):
        with h5py.File(str(path), "r") as f:
            raw = _select_hdf5_dataset(
                f, preferred_keys=("des_maps", "des_maps_wifi", "wifi"), label="WiFi"
            )
    else:
        mat = scio.loadmat(str(path))
        raw = _select_scipy_mat_array(
            mat, preferred_keys=("des_maps", "des_maps_wifi", "wifi"), label="WiFi"
        )

    return normalize_wifi_bs1_shape(
        raw,
        expected_timesteps=expected_timesteps,
        expected_h=expected_h,
        expected_w=expected_w,
    )


def load_gt_counts(
    gt_path: Union[str, Path],
    expected_timesteps: int = TOTAL_TIMESTEPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load ``gt_counts.mat`` (scipy or HDF5/v7.3) and verify ``sum(S1..S5) == Total``.

    Returns ``(targets_5zone (2280, 5), gt_total_raw (2280,))`` as float64.
    """
    path = Path(gt_path)
    if not path.is_file():
        raise FileNotFoundError(f"GT file not found: {path}")

    if h5py.is_hdf5(str(path)):
        with h5py.File(str(path), "r") as f:
            raw = _select_hdf5_dataset(f, preferred_keys=("gt_counts",), label="gt_counts")
    else:
        mat = scio.loadmat(str(path))
        raw = _select_scipy_mat_array(mat, preferred_keys=("gt_counts",), label="gt_counts")

    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D gt_counts array, got shape {arr.shape}")

    if arr.shape == (expected_timesteps, 6) or (
        arr.shape[0] == expected_timesteps and arr.shape[1] >= 6
    ):
        aligned = arr
    elif arr.shape == (6, expected_timesteps) or (
        arr.shape[1] == expected_timesteps and arr.shape[0] >= 6
    ):
        aligned = arr.T
    else:
        raise ValueError(
            f"gt_counts shape {arr.shape} cannot be aligned to ({expected_timesteps}, 6)."
        )

    aligned_f64 = aligned.astype(np.float64)
    if not np.isfinite(aligned_f64[:, :6]).all():
        raise ValueError("gt_counts contains non-finite values.")
    if not np.allclose(aligned_f64[:, :5].sum(axis=1), aligned_f64[:, 5], atol=1e-4):
        raise AssertionError("GT invariant violated: sum(gt_counts[:, :5]) != gt_counts[:, 5]")
    return np.ascontiguousarray(aligned_f64[:, :5]), np.ascontiguousarray(aligned_f64[:, 5])


# ---------------------------------------------------------------------------
# Prediction NPZ / directory loaders with explicit zone ordering
# ---------------------------------------------------------------------------
# Explicit column-order metadata keys honored for both 5-column and 3-column arrays.
# Note: 'seen_cameras' and 'video_list' are NOT treated as 5-column output ordering
# because standard eval_offline.py exports 5-column preds in canonical [S1..S5] order
# alongside seen_cameras=[3, 5, 4].
EXPLICIT_COL_ORDER_KEYS: Tuple[str, ...] = (
    "zone_order",
    "col_order",
    "column_order",
    "columns",
    "camera_order",
)
FALLBACK_3COL_ORDER_KEYS: Tuple[str, ...] = ("seen_cameras", "cameras", "video_list")
CANONICAL_5_ZONE_ORDER: Tuple[int, ...] = (1, 2, 3, 4, 5)


def _extract_col_order_meta(
    npz: np.lib.npyio.NpzFile,
    allow_fallback_3col: bool = False,
) -> Tuple[Optional[List[int]], Optional[str]]:
    for key in EXPLICIT_COL_ORDER_KEYS:
        if key in npz.files:
            vals = [int(x) for x in np.asarray(npz[key]).reshape(-1).tolist()]
            return vals, key
    if allow_fallback_3col:
        for key in FALLBACK_3COL_ORDER_KEYS:
            if key in npz.files:
                vals = [int(x) for x in np.asarray(npz[key]).reshape(-1).tolist()]
                return vals, key
    return None, None


def _parse_zone_order_arg(zone_order: Optional[Union[str, Sequence[int]]]) -> Optional[List[int]]:
    if zone_order is None:
        return None
    if isinstance(zone_order, str):
        parts = [p.strip() for p in zone_order.split(",") if p.strip() != ""]
        if not parts:
            raise ValueError(f"Empty zone_order string: {zone_order!r}")
        return [int(p) for p in parts]
    return [int(x) for x in zone_order]


def _align_5_cols(
    preds: np.ndarray,
    explicit_col_order: Optional[Sequence[int]],
    source_label: str,
) -> Tuple[np.ndarray, List[int]]:
    """Reorder ``(N, 5)`` predictions into canonical ``[S1, S2, S3, S4, S5]`` order."""
    arr = np.asarray(preds, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected 5-column predictions in {source_label}, got shape {arr.shape}.")
    if explicit_col_order is None:
        return np.ascontiguousarray(arr), list(CANONICAL_5_ZONE_ORDER)

    order = [int(x) for x in explicit_col_order]
    if len(order) != 5 or sorted(order) != list(CANONICAL_5_ZONE_ORDER):
        raise ValueError(
            f"Unsupported 5-column zone_order metadata {order} in {source_label}; "
            f"expected a permutation of [1, 2, 3, 4, 5]."
        )
    perm = [order.index(z) for z in CANONICAL_5_ZONE_ORDER]
    return np.ascontiguousarray(arr[:, perm]), list(CANONICAL_5_ZONE_ORDER)


def _align_visible_3_cols(
    preds: np.ndarray,
    zone_order_meta: Optional[Sequence[int]],
    source_label: str,
    meta_is_explicit: bool = True,
    default_order: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, List[int]]:
    """Map ``(N, 5)`` or ``(N, 3)`` predictions to canonical ``(N, 3)`` ordered ``[S3, S4, S5]``.

    - For 5-column arrays: honor explicit column-order metadata (e.g. ``zone_order=[3, 5, 4, 2, 1]``)
      by first reordering into canonical ``[S1, S2, S3, S4, S5]``, then selecting ``[S3, S4, S5]``.
      When no explicit column-order metadata is present, assume canonical ``[1, 2, 3, 4, 5]``.
    - For 3-column arrays: honor explicit/fallback metadata (e.g. ``zone_order=[3, 5, 4]``), or
      default to ``[3, 4, 5]`` (``[S3, S4, S5]``) when absent.
    """
    arr = np.asarray(preds, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D predictions in {source_label}, got shape {arr.shape}.")

    if arr.shape[1] == 5:
        order_5 = list(zone_order_meta) if zone_order_meta is not None else None
        if order_5 is None and default_order is not None and len(default_order) == 5:
            order_5 = list(default_order)
        if order_5 is not None and not meta_is_explicit and len(order_5) != 5:
            order_5 = None
        aligned_5, _ = _align_5_cols(arr, order_5, source_label)
        return np.ascontiguousarray(aligned_5[:, list(VISIBLE_ZONE_INDICES)]), list(VISIBLE_ZONE_ORDER)

    if arr.shape[1] == 3:
        order_3: Optional[List[int]] = None
        if zone_order_meta is not None:
            raw_order = [int(x) for x in zone_order_meta]
            if meta_is_explicit:
                if len(raw_order) != 3 or sorted(raw_order) != list(VISIBLE_ZONE_ORDER):
                    raise ValueError(
                        f"Unsupported 3-column zone_order metadata {raw_order} in {source_label}; "
                        f"expected a permutation of [3, 4, 5]."
                    )
                order_3 = raw_order
            else:
                cand = raw_order[:3] if len(raw_order) > 3 else raw_order
                if len(cand) != 3 or sorted(cand) != list(VISIBLE_ZONE_ORDER):
                    raise ValueError(
                        f"Unsupported 3-column camera/zone order metadata {raw_order} in {source_label}; "
                        f"expected a permutation of [3, 4, 5]."
                    )
                order_3 = cand
        elif default_order is not None:
            cand = [int(x) for x in default_order]
            if len(cand) != 3 or sorted(cand) != list(VISIBLE_ZONE_ORDER):
                raise ValueError(
                    f"Unsupported default 3-column zone_order {cand} for {source_label}; "
                    f"expected a permutation of [3, 4, 5]."
                )
            order_3 = cand

        if order_3 is not None:
            perm = [order_3.index(z) for z in VISIBLE_ZONE_ORDER]
            return np.ascontiguousarray(arr[:, perm]), list(VISIBLE_ZONE_ORDER)
        return np.ascontiguousarray(arr), list(VISIBLE_ZONE_ORDER)

    raise ValueError(
        f"Expected predictions with 3 or 5 columns in {source_label}, got shape {arr.shape}."
    )


def _place_split_array(
    full: np.ndarray,
    values: np.ndarray,
    indices: Optional[np.ndarray],
    default_indices: np.ndarray,
    label: str,
    allowed_indices: Optional[np.ndarray] = None,
) -> None:
    """Place ``values`` into ``full`` while strictly enforcing split isolation.

    When ``allowed_indices`` is provided (i.e. loading a ``val``- or ``test``-labeled
    source):
    - Without ``indices``: a full-length ``len(full)`` array writes ONLY
      ``values[allowed_indices]`` into ``full[allowed_indices]``; a split-length
      array writes into ``allowed_indices``.
    - With ``indices``: indices that form a full-timeline bijection ``0..len(full)-1``
      copy ONLY ``allowed_indices``; otherwise any index outside ``allowed_indices``
      raises ``ValueError`` (cross-split contamination).
    """
    target_idx = (
        np.asarray(allowed_indices, dtype=np.int64)
        if allowed_indices is not None
        else np.asarray(default_indices, dtype=np.int64)
    )
    allowed_set = set(target_idx.tolist()) if allowed_indices is not None else None

    if indices is None:
        if len(values) == len(full):
            if allowed_indices is not None:
                full[target_idx] = values[target_idx]
            else:
                full[:] = values
            return
        if len(values) == len(target_idx):
            full[target_idx] = values
            return
        raise ValueError(
            f"Cannot align {label} of length {len(values)} without explicit indices "
            f"(expected {len(target_idx)} or {len(full)})."
        )

    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if len(idx) != len(values):
        raise ValueError(f"Index length {len(idx)} != values length {len(values)} for {label}.")
    if np.any(idx < 0) or np.any(idx >= len(full)):
        raise ValueError(f"Out-of-range indices in {label}: min={idx.min()}, max={idx.max()}.")
    idx_set = set(idx.tolist())
    if len(idx_set) != len(idx):
        raise ValueError(f"Duplicate indices found in {label}.")

    if allowed_set is not None and not idx_set.issubset(allowed_set):
        if len(idx) == len(full) and idx_set == set(range(len(full))):
            tmp = np.empty_like(full)
            tmp[idx] = values
            full[target_idx] = tmp[target_idx]
            return
        bad_sample = sorted(idx_set - allowed_set)[:5]
        raise ValueError(
            f"Cross-split index contamination detected in {label}: "
            f"found {len(idx_set - allowed_set)} indices outside allowed split (sample: {bad_sample})."
        )
    full[idx] = values


def _resolve_video_meta_for_array(
    npz: np.lib.npyio.NpzFile,
    ncols: int,
    override_order: Optional[Sequence[int]],
    source_label: str,
) -> Tuple[Optional[List[int]], bool, str]:
    allow_fb = ncols == 3
    meta_order, meta_key = _extract_col_order_meta(npz, allow_fallback_3col=allow_fb)
    is_explicit = meta_key in EXPLICIT_COL_ORDER_KEYS if meta_key is not None else False

    if override_order is not None:
        ov = [int(x) for x in override_order]
        if meta_order is not None and is_explicit and ov != meta_order:
            raise ValueError(
                f"Conflicting zone_order for {source_label}: CLI override {ov} != "
                f"file metadata {meta_key}={meta_order}."
            )
        return ov, True, f"cli_{ov}"
    if meta_order is not None:
        return meta_order, is_explicit, f"meta_{meta_key}_{meta_order}"
    if ncols == 5:
        return None, False, "default_1_2_3_4_5"
    return None, False, "default_3_4_5"


def _load_single_npz_into_full(
    npz_path: Path,
    full_3: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    default_split: Optional[str] = None,
    override_zone_order: Optional[Sequence[int]] = None,
) -> Tuple[List[int], str]:
    with np.load(npz_path, allow_pickle=False) as npz:
        has_split_keys = "val_preds" in npz.files or "test_preds" in npz.files
        if has_split_keys:
            if default_split == "val":
                if "val_preds" not in npz.files:
                    raise ValueError(f"{npz_path} is val-labeled but missing 'val_preds'.")
                raw_va = np.asarray(npz["val_preds"])
                if raw_va.ndim != 2:
                    raise ValueError(f"Expected 2D val_preds in {npz_path}, got shape {raw_va.shape}.")
                order_meta, is_exp, order_desc = _resolve_video_meta_for_array(
                    npz, raw_va.shape[1], override_zone_order, f"{npz_path}:val_preds"
                )
                val_arr, resolved_order = _align_visible_3_cols(
                    raw_va, order_meta, f"{npz_path}:val_preds", meta_is_explicit=is_exp
                )
                v_idx = npz["val_indices"] if "val_indices" in npz.files else None
                _place_split_array(
                    full_3, val_arr, v_idx, va_idx, f"{npz_path}:val_preds", allowed_indices=va_idx
                )
                source_desc = f"single_npz_val_only_{order_desc}"
            elif default_split == "test":
                if "test_preds" not in npz.files:
                    raise ValueError(f"{npz_path} is test-labeled but missing 'test_preds'.")
                raw_te = np.asarray(npz["test_preds"])
                if raw_te.ndim != 2:
                    raise ValueError(f"Expected 2D test_preds in {npz_path}, got shape {raw_te.shape}.")
                order_meta, is_exp, order_desc = _resolve_video_meta_for_array(
                    npz, raw_te.shape[1], override_zone_order, f"{npz_path}:test_preds"
                )
                test_arr, resolved_order = _align_visible_3_cols(
                    raw_te, order_meta, f"{npz_path}:test_preds", meta_is_explicit=is_exp
                )
                t_idx = npz["test_indices"] if "test_indices" in npz.files else None
                _place_split_array(
                    full_3, test_arr, t_idx, te_idx, f"{npz_path}:test_preds", allowed_indices=te_idx
                )
                source_desc = f"single_npz_test_only_{order_desc}"
            else:
                if "val_preds" not in npz.files or "test_preds" not in npz.files:
                    raise ValueError(
                        f"{npz_path} must contain both 'val_preds' and 'test_preds' when using split keys."
                    )
                raw_va = np.asarray(npz["val_preds"])
                raw_te = np.asarray(npz["test_preds"])
                if raw_va.ndim != 2 or raw_te.ndim != 2:
                    raise ValueError(
                        f"Expected 2D val_preds/test_preds in {npz_path}, got {raw_va.shape}, {raw_te.shape}."
                    )
                order_meta_v, is_exp_v, order_desc = _resolve_video_meta_for_array(
                    npz, raw_va.shape[1], override_zone_order, f"{npz_path}:val_preds"
                )
                order_meta_t, is_exp_t, _ = _resolve_video_meta_for_array(
                    npz, raw_te.shape[1], override_zone_order, f"{npz_path}:test_preds"
                )
                val_arr, resolved_order = _align_visible_3_cols(
                    raw_va, order_meta_v, f"{npz_path}:val_preds", meta_is_explicit=is_exp_v
                )
                test_arr, _ = _align_visible_3_cols(
                    raw_te, order_meta_t, f"{npz_path}:test_preds", meta_is_explicit=is_exp_t
                )
                v_idx = npz["val_indices"] if "val_indices" in npz.files else None
                t_idx = npz["test_indices"] if "test_indices" in npz.files else None
                _place_split_array(
                    full_3, val_arr, v_idx, va_idx, f"{npz_path}:val_preds", allowed_indices=va_idx
                )
                _place_split_array(
                    full_3, test_arr, t_idx, te_idx, f"{npz_path}:test_preds", allowed_indices=te_idx
                )
                source_desc = f"single_npz_val_test_{order_desc}"
        elif "preds" in npz.files:
            raw_p = np.asarray(npz["preds"])
            if raw_p.ndim != 2:
                raise ValueError(f"Expected 2D preds in {npz_path}, got shape {raw_p.shape}.")
            order_meta, is_exp, order_desc = _resolve_video_meta_for_array(
                npz, raw_p.shape[1], override_zone_order, f"{npz_path}:preds"
            )
            preds_arr, resolved_order = _align_visible_3_cols(
                raw_p, order_meta, f"{npz_path}:preds", meta_is_explicit=is_exp
            )
            idx = npz["indices"] if "indices" in npz.files else None
            if default_split == "val":
                default_idx = va_idx
                allowed_idx: Optional[np.ndarray] = va_idx
            elif default_split == "test":
                default_idx = te_idx
                allowed_idx = te_idx
            else:
                default_idx = np.arange(len(full_3), dtype=np.int64)
                allowed_idx = None
            _place_split_array(
                full_3, preds_arr, idx, default_idx, f"{npz_path}:preds", allowed_indices=allowed_idx
            )
            source_desc = f"single_npz_preds_{order_desc}"
        else:
            raise ValueError(
                f"{npz_path} does not contain 'preds' or ('val_preds', 'test_preds'). "
                f"Found keys: {npz.files}."
            )
    return resolved_order, source_desc


def _match_cam_id(filename: str) -> Optional[int]:
    m = re.search(r"(?:^|[_\-\.])(?:cam|video|v|s)([345])(?=$|[_\-\.])", filename.lower())
    if m:
        return int(m.group(1))
    return None


def _match_split_name(filename: str) -> Optional[str]:
    stem = Path(filename).stem.lower()
    has_val = bool(re.search(r"(?:^|[_\-])val(?:$|[_\-])", stem))
    has_test = bool(re.search(r"(?:^|[_\-])test(?:$|[_\-])", stem))
    if has_val and not has_test:
        return "val"
    if has_test and not has_val:
        return "test"
    return None


def _load_per_camera_npz_into_full(
    npz_path: Path,
    col_vec: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    default_split: Optional[str] = None,
) -> None:
    def _squeeze_1d(arr: np.ndarray, label: str) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 2 and a.shape[1] == 1:
            return a[:, 0]
        if a.ndim == 1:
            return a
        raise ValueError(f"Expected 1D or (N, 1) per-camera preds in {label}, got shape {a.shape}.")

    with np.load(npz_path, allow_pickle=False) as npz:
        if "val_preds" in npz.files or "test_preds" in npz.files:
            if default_split in (None, "val") and "val_preds" in npz.files:
                v = _squeeze_1d(npz["val_preds"], f"{npz_path}:val_preds")
                vi = npz["val_indices"] if "val_indices" in npz.files else None
                _place_split_array(
                    col_vec, v, vi, va_idx, f"{npz_path}:val_preds", allowed_indices=va_idx
                )
            elif default_split == "val":
                raise ValueError(f"Per-camera val file {npz_path} is missing 'val_preds'.")
            if default_split in (None, "test") and "test_preds" in npz.files:
                t = _squeeze_1d(npz["test_preds"], f"{npz_path}:test_preds")
                ti = npz["test_indices"] if "test_indices" in npz.files else None
                _place_split_array(
                    col_vec, t, ti, te_idx, f"{npz_path}:test_preds", allowed_indices=te_idx
                )
            elif default_split == "test":
                raise ValueError(f"Per-camera test file {npz_path} is missing 'test_preds'.")
        elif "preds" in npz.files:
            p = _squeeze_1d(npz["preds"], f"{npz_path}:preds")
            pi = npz["indices"] if "indices" in npz.files else None
            if default_split == "val":
                default_idx = va_idx
                allowed_idx: Optional[np.ndarray] = va_idx
            elif default_split == "test":
                default_idx = te_idx
                allowed_idx = te_idx
            else:
                default_idx = np.arange(len(col_vec), dtype=np.int64)
                allowed_idx = None
            _place_split_array(
                col_vec, p, pi, default_idx, f"{npz_path}:preds", allowed_indices=allowed_idx
            )
        else:
            raise ValueError(
                f"Per-camera file {npz_path} must contain 'preds' or 'val_preds'/'test_preds'. "
                f"Found keys: {npz.files}."
            )


def load_video_preds(
    path: Union[str, Path],
    expected_timesteps: int = TOTAL_TIMESTEPS,
    va_idx: Optional[np.ndarray] = None,
    te_idx: Optional[np.ndarray] = None,
    zone_order: Optional[Union[str, Sequence[int]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load Protocol B unimodal V3/V4/V5 predictions into ``(2280, 3)`` ordered ``[S3, S4, S5]``.

    Column order conventions:
    - 5-column inputs: honor explicit column-order metadata (``zone_order``, ``col_order``,
      ``column_order``, ``columns``, ``camera_order``) before selecting ``[S3, S4, S5]``;
      when absent, assume canonical ``[1, 2, 3, 4, 5]`` (``[S1..S5]``).
    - 3-column inputs: honor explicit metadata or fallback ``seen_cameras``/``cameras``/
      ``video_list``; when absent, default to ``[3, 4, 5]`` (``[S3, S4, S5]``).
    - Split-labeled files/keys (``val``/``test``) are strictly isolated to ``va_idx``/``te_idx``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video predictions path not found: {p}")

    if va_idx is None or te_idx is None:
        _, default_va, default_te = get_protocol_b_splits()
        va_idx = default_va if va_idx is None else np.asarray(va_idx, dtype=np.int64)
        te_idx = default_te if te_idx is None else np.asarray(te_idx, dtype=np.int64)

    override_order = _parse_zone_order_arg(zone_order)
    full_3 = np.full((expected_timesteps, 3), np.nan, dtype=np.float64)
    meta: Dict[str, Any] = {
        "input_path": str(p),
        "resolved_zone_order": list(VISIBLE_ZONE_ORDER),
        "video_list_default": list(VIDEO_LIST_DEFAULT),
        "override_zone_order": override_order,
    }

    if p.is_file():
        order, desc = _load_single_npz_into_full(
            p, full_3, va_idx, te_idx, override_zone_order=override_order
        )
        meta["resolved_zone_order"] = order
        meta["resolution_mode"] = desc
    else:
        npz_files = sorted(f for f in p.glob("*.npz") if f.is_file())
        if not npz_files:
            raise FileNotFoundError(f"No .npz files found in directory: {p}")

        val_file = p / "val.npz"
        test_file = p / "test.npz"
        if val_file.is_file() and test_file.is_file():
            order_v, desc_v = _load_single_npz_into_full(
                val_file, full_3, va_idx, te_idx, "val", override_zone_order=override_order
            )
            order_t, desc_t = _load_single_npz_into_full(
                test_file, full_3, va_idx, te_idx, "test", override_zone_order=override_order
            )
            if order_v != order_t:
                raise ValueError(f"Zone order mismatch between val.npz ({order_v}) and test.npz ({order_t}).")
            meta["resolved_zone_order"] = order_v
            meta["resolution_mode"] = f"dir_val_test ({desc_v}; {desc_t})"
        else:
            cam_files: Dict[int, List[Path]] = {3: [], 4: [], 5: []}
            for f in npz_files:
                cid = _match_cam_id(f.name)
                if cid in cam_files:
                    cam_files[cid].append(f)

            if all(len(cam_files[c]) > 0 for c in (3, 4, 5)):
                for col_i, cam_id in enumerate(VISIBLE_ZONE_ORDER):
                    files = cam_files[cam_id]
                    if len(files) == 1:
                        _load_per_camera_npz_into_full(
                            files[0], full_3[:, col_i], va_idx, te_idx, _match_split_name(files[0].name)
                        )
                    else:
                        seen_splits: Dict[str, Path] = {}
                        for f in files:
                            sp = _match_split_name(f.name)
                            if sp is None:
                                raise ValueError(
                                    f"Ambiguous per-camera files for cam{cam_id} in {p}: "
                                    f"{[x.name for x in files]}"
                                )
                            if sp in seen_splits:
                                raise ValueError(
                                    f"Multiple '{sp}' files for cam{cam_id} in {p}: "
                                    f"{seen_splits[sp].name}, {f.name}"
                                )
                            seen_splits[sp] = f
                            _load_per_camera_npz_into_full(f, full_3[:, col_i], va_idx, te_idx, sp)
                meta["resolution_mode"] = "dir_per_camera"
            else:
                val_matches = [f for f in npz_files if _match_split_name(f.name) == "val"]
                test_matches = [f for f in npz_files if _match_split_name(f.name) == "test"]
                if len(val_matches) == 1 and len(test_matches) == 1:
                    order_v, desc_v = _load_single_npz_into_full(
                        val_matches[0], full_3, va_idx, te_idx, "val", override_zone_order=override_order
                    )
                    order_t, desc_t = _load_single_npz_into_full(
                        test_matches[0], full_3, va_idx, te_idx, "test", override_zone_order=override_order
                    )
                    if order_v != order_t:
                        raise ValueError(
                            f"Zone order mismatch between {val_matches[0].name} ({order_v}) "
                            f"and {test_matches[0].name} ({order_t})."
                        )
                    meta["resolved_zone_order"] = order_v
                    meta["resolution_mode"] = (
                        f"dir_split_glob ({val_matches[0].name}, {test_matches[0].name}; {desc_v}; {desc_t})"
                    )
                else:
                    raise ValueError(
                        f"Could not unambiguously resolve video prediction .npz files in {p}. "
                        f"Found: {[f.name for f in npz_files]}. "
                        f"Provide val.npz & test.npz, or per-camera files for cams 3, 4, 5."
                    )

    if not np.isfinite(full_3[va_idx]).all():
        raise ValueError("Missing or non-finite video predictions on Protocol B val indices.")
    if not np.isfinite(full_3[te_idx]).all():
        raise ValueError("Missing or non-finite video predictions on Protocol B test indices.")
    return full_3, meta


def load_b0_preds(
    path: Union[str, Path],
    expected_timesteps: int = TOTAL_TIMESTEPS,
    va_idx: Optional[np.ndarray] = None,
    te_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load Protocol B B0 WiFi-only ``(2280, 5)`` predictions in canonical ``[S1..S5]`` order.

    Honors explicit 5-column order metadata (``zone_order``, ``col_order``, ``column_order``,
    ``columns``, ``camera_order``) when present and strictly isolates ``val``/``test`` writes.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"B0 predictions path not found: {p}")

    if va_idx is None or te_idx is None:
        _, default_va, default_te = get_protocol_b_splits()
        va_idx = default_va if va_idx is None else np.asarray(va_idx, dtype=np.int64)
        te_idx = default_te if te_idx is None else np.asarray(te_idx, dtype=np.int64)

    full_5 = np.full((expected_timesteps, 5), np.nan, dtype=np.float64)

    def _align_b0(npz: np.lib.npyio.NpzFile, arr: np.ndarray, label: str) -> np.ndarray:
        meta_order, _ = _extract_col_order_meta(npz, allow_fallback_3col=False)
        aligned, _ = _align_5_cols(arr, meta_order, label)
        return aligned

    def _load_one(npz_path: Path, default_split: Optional[str] = None) -> None:
        with np.load(npz_path, allow_pickle=False) as npz:
            if "val_preds" in npz.files or "test_preds" in npz.files:
                if default_split == "val":
                    if "val_preds" not in npz.files:
                        raise ValueError(f"{npz_path} is val-labeled but missing 'val_preds'.")
                    va = _align_b0(npz, npz["val_preds"], f"{npz_path}:val_preds")
                    vi = npz["val_indices"] if "val_indices" in npz.files else None
                    _place_split_array(
                        full_5, va, vi, va_idx, f"{npz_path}:val_preds", allowed_indices=va_idx
                    )
                elif default_split == "test":
                    if "test_preds" not in npz.files:
                        raise ValueError(f"{npz_path} is test-labeled but missing 'test_preds'.")
                    te = _align_b0(npz, npz["test_preds"], f"{npz_path}:test_preds")
                    ti = npz["test_indices"] if "test_indices" in npz.files else None
                    _place_split_array(
                        full_5, te, ti, te_idx, f"{npz_path}:test_preds", allowed_indices=te_idx
                    )
                else:
                    if "val_preds" not in npz.files or "test_preds" not in npz.files:
                        raise ValueError(
                            f"{npz_path} must contain both 'val_preds' and 'test_preds' when using split keys."
                        )
                    va = _align_b0(npz, npz["val_preds"], f"{npz_path}:val_preds")
                    te = _align_b0(npz, npz["test_preds"], f"{npz_path}:test_preds")
                    vi = npz["val_indices"] if "val_indices" in npz.files else None
                    ti = npz["test_indices"] if "test_indices" in npz.files else None
                    _place_split_array(
                        full_5, va, vi, va_idx, f"{npz_path}:val_preds", allowed_indices=va_idx
                    )
                    _place_split_array(
                        full_5, te, ti, te_idx, f"{npz_path}:test_preds", allowed_indices=te_idx
                    )
            elif "preds" in npz.files:
                pr = _align_b0(npz, npz["preds"], f"{npz_path}:preds")
                pi = npz["indices"] if "indices" in npz.files else None
                if default_split == "val":
                    default_idx = va_idx
                    allowed_idx: Optional[np.ndarray] = va_idx
                elif default_split == "test":
                    default_idx = te_idx
                    allowed_idx = te_idx
                else:
                    default_idx = np.arange(expected_timesteps, dtype=np.int64)
                    allowed_idx = None
                _place_split_array(
                    full_5, pr, pi, default_idx, f"{npz_path}:preds", allowed_indices=allowed_idx
                )
            else:
                raise ValueError(
                    f"{npz_path} must contain 'preds' or ('val_preds', 'test_preds'). "
                    f"Found keys: {npz.files}."
                )

    if p.is_file():
        _load_one(p)
        mode = "single_npz"
    else:
        val_file = p / "val.npz"
        test_file = p / "test.npz"
        if val_file.is_file() and test_file.is_file():
            _load_one(val_file, "val")
            _load_one(test_file, "test")
            mode = "dir_val_test"
        else:
            npz_files = sorted(f for f in p.glob("*.npz") if f.is_file())
            val_matches = [f for f in npz_files if _match_split_name(f.name) == "val"]
            test_matches = [f for f in npz_files if _match_split_name(f.name) == "test"]
            if len(val_matches) == 1 and len(test_matches) == 1:
                _load_one(val_matches[0], "val")
                _load_one(test_matches[0], "test")
                mode = f"dir_split_glob ({val_matches[0].name}, {test_matches[0].name})"
            else:
                raise ValueError(
                    f"Could not unambiguously resolve B0 prediction .npz files in {p}. "
                    f"Found: {[f.name for f in npz_files]}."
                )

    if not np.isfinite(full_5[va_idx, :2]).all():
        raise ValueError("Missing or non-finite B0 S1/S2 predictions on Protocol B val indices.")
    if not np.isfinite(full_5[te_idx, :2]).all():
        raise ValueError("Missing or non-finite B0 S1/S2 predictions on Protocol B test indices.")
    return full_5, {"input_path": str(p), "resolution_mode": mode}


# ---------------------------------------------------------------------------
# Grid downsampling & strictly causal within-segment smoothing
# ---------------------------------------------------------------------------
def downsample_wifi_to_grid(wifi_maps: np.ndarray) -> np.ndarray:
    """Sum non-overlapping ``20x20`` blocks of ``(T, 140, 80)`` maps into ``(T, 7, 4)`` float64."""
    arr = np.asarray(wifi_maps, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (WIFI_HEIGHT, WIFI_WIDTH):
        raise ValueError(
            f"Expected WiFi maps shaped (T, {WIFI_HEIGHT}, {WIFI_WIDTH}), got {arr.shape}."
        )
    t_len = arr.shape[0]
    grid = arr.reshape(t_len, GRID_ROWS, GRID_CELL_H, GRID_COLS, GRID_CELL_W).sum(axis=(2, 4))
    return np.ascontiguousarray(grid, dtype=np.float64)


def smooth_wifi_grid_segments(
    grid: np.ndarray,
    segments: Sequence[Tuple[int, int]],
    smooth_k: int = 1,
) -> np.ndarray:
    """Apply strictly causal trailing mean inside each contiguous segment.

    Positions outside ``segments`` are filled with ``np.nan`` so no function can
    inadvertently read across guard or split boundaries.
    """
    if smooth_k < 1:
        raise ValueError(f"smooth_k must be >= 1, got {smooth_k}")
    arr = np.asarray(grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (GRID_ROWS, GRID_COLS):
        raise ValueError(f"Expected grid shaped (T, {GRID_ROWS}, {GRID_COLS}), got {arr.shape}.")

    out = np.full_like(arr, np.nan, dtype=np.float64)
    for seg_start, seg_end in segments:
        if seg_start < 0 or seg_end > len(arr) or seg_end <= seg_start:
            raise ValueError(f"Invalid segment ({seg_start}, {seg_end}) for grid length {len(arr)}.")
        seg = arr[seg_start:seg_end]
        if smooth_k == 1:
            out[seg_start:seg_end] = seg
        else:
            for i in range(len(seg)):
                lo = max(0, i - smooth_k + 1)
                out[seg_start + i] = seg[lo : i + 1].mean(axis=0)
    return out


# ---------------------------------------------------------------------------
# Strict fixed-quota upload schedule state machines (ZERO video/GT peeking)
# ---------------------------------------------------------------------------
def _validate_schedule_params(block_len: int, quota: int, cooldown: int = 0) -> None:
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    if quota < 1 or quota > block_len:
        raise ValueError(f"quota must satisfy 1 <= quota <= block_len ({block_len}), got {quota}")
    if cooldown < 0:
        raise ValueError(f"cooldown must be >= 0, got {cooldown}")


def schedule_wifi_trigger(
    grid_block: np.ndarray,
    quota: int,
    threshold: float,
    metric: str = "spatial_l1",
    cooldown: int = 0,
) -> np.ndarray:
    """Compute exact-quota synchronized 3-camera upload mask using WiFi grid ONLY.

    Rules:
    - ``k = 0`` is always a mandatory upload.
    - When ``remaining_quota == remaining_seconds``, force upload (overrides
      both ``threshold`` and ``cooldown``) to guarantee exact ``quota`` uploads.
    - Otherwise upload iff ``(k - last_upload_k) >= cooldown`` and score ``> threshold``.
    """
    g = np.asarray(grid_block, dtype=np.float64)
    if g.ndim != 3:
        raise ValueError(f"Expected grid_block shaped (block_len, H, W), got {g.shape}")
    block_len = g.shape[0]
    _validate_schedule_params(block_len, quota, cooldown)
    if metric not in ("spatial_l1", "wifi_total"):
        raise ValueError(f"Unsupported trigger metric {metric!r}.")

    mask = np.zeros(block_len, dtype=bool)
    mask[0] = True
    last_k = 0
    remaining_quota = quota - 1
    ref = g[0]
    ref_total = float(ref.sum())

    for k in range(1, block_len):
        if remaining_quota == 0:
            break
        remaining_seconds = block_len - k
        if remaining_quota == remaining_seconds:
            do_upload = True
        elif (k - last_k) >= cooldown:
            if metric == "spatial_l1":
                score = float(np.abs(g[k] - ref).sum())
            else:
                score = abs(float(g[k].sum()) - ref_total)
            do_upload = score > threshold
        else:
            do_upload = False

        if do_upload:
            mask[k] = True
            last_k = k
            ref = g[k]
            ref_total = float(ref.sum())
            remaining_quota -= 1

    if int(mask.sum()) != quota:
        raise AssertionError(f"Quota invariant violated: got {int(mask.sum())}, expected {quota}")
    return mask


def schedule_uniform(block_len: int, quota: int) -> np.ndarray:
    """Deterministic uniform upload mask with mandatory ``k=0`` and exact ``quota`` uploads."""
    _validate_schedule_params(block_len, quota, cooldown=0)
    idx = np.asarray([(i * block_len) // quota for i in range(quota)], dtype=np.int64)
    if len(set(idx.tolist())) != quota or idx[0] != 0 or idx[-1] >= block_len:
        raise AssertionError(f"Invalid uniform schedule indices: {idx}")
    mask = np.zeros(block_len, dtype=bool)
    mask[idx] = True
    return mask


def schedule_random(block_len: int, quota: int, rng: np.random.Generator) -> np.ndarray:
    """Random upload mask with mandatory ``k=0`` and ``quota - 1`` uniform draws without replacement."""
    _validate_schedule_params(block_len, quota, cooldown=0)
    mask = np.zeros(block_len, dtype=bool)
    mask[0] = True
    if quota > 1:
        chosen = rng.choice(np.arange(1, block_len, dtype=np.int64), size=quota - 1, replace=False)
        mask[chosen] = True
    return mask


def compute_block_schedules(
    strategy: str,
    smoothed_grid: np.ndarray,
    blocks: Sequence[ReplayBlock],
    quota: int,
    threshold: Optional[float] = None,
    cooldown: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """Generate upload masks for all blocks using ONLY WiFi grids (never video/GT)."""
    masks: List[np.ndarray] = []
    for blk in blocks:
        block_len = len(blk.indices)
        if strategy == "spatial_l1_trigger":
            if threshold is None:
                raise ValueError("threshold is required for spatial_l1_trigger.")
            m = schedule_wifi_trigger(
                smoothed_grid[blk.indices], quota=quota, threshold=threshold, metric="spatial_l1", cooldown=cooldown
            )
        elif strategy == "wifi_total_trigger":
            if threshold is None:
                raise ValueError("threshold is required for wifi_total_trigger.")
            m = schedule_wifi_trigger(
                smoothed_grid[blk.indices], quota=quota, threshold=threshold, metric="wifi_total", cooldown=cooldown
            )
        elif strategy == "uniform":
            m = schedule_uniform(block_len, quota=quota)
        elif strategy == "random":
            if rng is None:
                raise ValueError("rng is required for random strategy.")
            m = schedule_random(block_len, quota=quota, rng=rng)
        else:
            raise ValueError(f"Unknown strategy {strategy!r}. Expected one of {STRATEGIES}.")
        masks.append(m)
    return masks


# ---------------------------------------------------------------------------
# Strict zero-peeking replay engine
# ---------------------------------------------------------------------------
def replay_block(
    block_indices: np.ndarray,
    upload_mask: np.ndarray,
    video_preds_3: np.ndarray,
    b0_preds_5: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replay one block reading ``video_preds_3`` ONLY at uploaded timestamps.

    Unseen zones ``S1, S2`` (cols 0, 1) are copied verbatim from ``b0_preds_5``.
    Visible zones ``S3, S4, S5`` (cols 2, 3, 4) hold the last uploaded video prediction.
    """
    idx = np.asarray(block_indices, dtype=np.int64)
    mask = np.asarray(upload_mask, dtype=bool)
    if idx.ndim != 1 or mask.shape != idx.shape:
        raise ValueError(f"Shape mismatch: block_indices={idx.shape}, upload_mask={mask.shape}")
    if len(idx) == 0 or not mask[0]:
        raise ValueError("Block must be non-empty and upload_mask[0] must be True.")

    block_len = len(idx)
    preds_5 = np.empty((block_len, 5), dtype=np.float64)
    preds_5[:, :2] = np.asarray(b0_preds_5[idx, :2], dtype=np.float64)
    staleness = np.empty(block_len, dtype=np.int64)

    last_vis: Optional[np.ndarray] = None
    last_k = 0
    for k in range(block_len):
        if mask[k]:
            # Only index video_preds_3 at uploaded frames (strict zero peeking)
            last_vis = np.array(video_preds_3[int(idx[k])], dtype=np.float64, copy=True)
            last_k = k
        assert last_vis is not None
        preds_5[k, 2:5] = last_vis
        staleness[k] = k - last_k

    return preds_5, staleness


def replay_blocks(
    strategy: str,
    blocks: Sequence[ReplayBlock],
    block_masks: Sequence[np.ndarray],
    video_preds_3: np.ndarray,
    b0_preds_5: np.ndarray,
    gt_5: np.ndarray,
    gt_total_raw: np.ndarray,
) -> StrategyTrace:
    """Replay a sequence of blocks and pack into a ``StrategyTrace``."""
    if len(blocks) != len(block_masks):
        raise ValueError("blocks and block_masks must have the same length.")
    if len(blocks) == 0:
        raise ValueError("No complete blocks available to replay.")

    block_len = len(blocks[0].indices)
    num_blocks = len(blocks)

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    gt_tot_list: List[np.ndarray] = []
    b0_list: List[np.ndarray] = []
    idx_list: List[np.ndarray] = []
    off_list: List[np.ndarray] = []
    bid_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    stale_list: List[np.ndarray] = []

    blk_indices_mat = np.empty((num_blocks, block_len), dtype=np.int64)
    blk_offsets_vec = np.empty(num_blocks, dtype=np.int64)
    blk_masks_mat = np.empty((num_blocks, block_len), dtype=bool)
    blk_stale_mat = np.empty((num_blocks, block_len), dtype=np.int64)

    for b_pos, (blk, m) in enumerate(zip(blocks, block_masks)):
        if len(blk.indices) != block_len:
            raise ValueError("All blocks must share the same block_len.")
        p5, st = replay_block(blk.indices, m, video_preds_3, b0_preds_5)
        preds_list.append(p5)
        targets_list.append(np.asarray(gt_5[blk.indices], dtype=np.float64))
        gt_tot_list.append(np.asarray(gt_total_raw[blk.indices], dtype=np.float64))
        b0_list.append(np.asarray(b0_preds_5[blk.indices], dtype=np.float64))
        idx_list.append(blk.indices)
        off_list.append(np.full(block_len, blk.offset, dtype=np.int64))
        bid_list.append(np.full(block_len, blk.block_id, dtype=np.int64))
        mask_list.append(np.asarray(m, dtype=bool))
        stale_list.append(st)

        blk_indices_mat[b_pos] = blk.indices
        blk_offsets_vec[b_pos] = blk.offset
        blk_masks_mat[b_pos] = m
        blk_stale_mat[b_pos] = st

    return StrategyTrace(
        strategy=strategy,
        preds=np.concatenate(preds_list, axis=0),
        targets=np.concatenate(targets_list, axis=0),
        gt_total_raw=np.concatenate(gt_tot_list, axis=0),
        b0_preds=np.concatenate(b0_list, axis=0),
        indices=np.concatenate(idx_list, axis=0),
        offsets_per_row=np.concatenate(off_list, axis=0),
        block_ids_per_row=np.concatenate(bid_list, axis=0),
        upload_mask=np.concatenate(mask_list, axis=0),
        staleness=np.concatenate(stale_list, axis=0),
        block_indices=blk_indices_mat,
        block_offsets=blk_offsets_vec,
        block_masks=blk_masks_mat,
        block_staleness=blk_stale_mat,
    )


# ---------------------------------------------------------------------------
# Zero-leakage val-only threshold selection
# ---------------------------------------------------------------------------
def build_threshold_candidates(
    smoothed_grid: np.ndarray,
    val_blocks: Sequence[ReplayBlock],
    metric: str = "spatial_l1",
    num_quantiles: int = 101,
) -> np.ndarray:
    """Build deterministic threshold grid strictly from in-block ``val`` pairwise trigger scores."""
    scores_list: List[np.ndarray] = []
    for blk in val_blocks:
        g = smoothed_grid[blk.indices]
        if not np.isfinite(g).all():
            raise ValueError("Non-finite WiFi grid values encountered in val block.")
        if metric == "spatial_l1":
            flat = g.reshape(len(g), -1)
            # All pairwise L1 distances j > i inside this val block
            i_idx, j_idx = np.triu_indices(len(g), k=1)
            diffs = np.abs(flat[j_idx] - flat[i_idx]).sum(axis=1)
            scores_list.append(diffs)
        elif metric == "wifi_total":
            totals = g.sum(axis=(1, 2))
            i_idx, j_idx = np.triu_indices(len(g), k=1)
            diffs = np.abs(totals[j_idx] - totals[i_idx])
            scores_list.append(diffs)
        else:
            raise ValueError(f"Unsupported metric {metric!r}.")

    all_scores = np.concatenate(scores_list, axis=0) if scores_list else np.array([0.0], dtype=np.float64)
    if len(all_scores) == 0:
        q_vals = np.array([0.0], dtype=np.float64)
    else:
        q_vals = np.quantile(all_scores, np.linspace(0.0, 1.0, num_quantiles))
    candidates = np.unique(np.concatenate(([0.0], q_vals, [np.inf])))
    return candidates


def select_threshold_on_val(
    smoothed_grid_val: np.ndarray,
    val_blocks: Sequence[ReplayBlock],
    video_preds_3: np.ndarray,
    b0_preds_5: np.ndarray,
    gt_5: np.ndarray,
    gt_total_raw: np.ndarray,
    quota: int,
    metric: str = "spatial_l1",
    cooldown: int = 0,
    num_quantiles: int = 101,
) -> Dict[str, Any]:
    """Lock trigger threshold exclusively on ``val`` complete blocks minimizing visible 3-zone SumMAE."""
    strategy = "spatial_l1_trigger" if metric == "spatial_l1" else "wifi_total_trigger"
    candidates = build_threshold_candidates(
        smoothed_grid_val, val_blocks, metric=metric, num_quantiles=num_quantiles
    )

    best_tau = float(candidates[0])
    best_sum_mae = float("inf")
    seen_mask_signatures = set()

    for tau in candidates:
        tau_f = float(tau)
        masks = compute_block_schedules(
            strategy=strategy,
            smoothed_grid=smoothed_grid_val,
            blocks=val_blocks,
            quota=quota,
            threshold=tau_f,
            cooldown=cooldown,
        )
        sig = tuple(tuple(np.flatnonzero(m).tolist()) for m in masks)
        if sig in seen_mask_signatures:
            continue
        seen_mask_signatures.add(sig)

        trace = replay_blocks(
            strategy=strategy,
            blocks=val_blocks,
            block_masks=masks,
            video_preds_3=video_preds_3,
            b0_preds_5=b0_preds_5,
            gt_5=gt_5,
            gt_total_raw=gt_total_raw,
        )
        vis_mae = float(np.mean(np.abs(trace.preds[:, 2:5] - trace.targets[:, 2:5]), axis=0).sum())
        if vis_mae < best_sum_mae - 1e-12:
            best_sum_mae = vis_mae
            best_tau = tau_f

    return {
        "threshold": None if np.isinf(best_tau) else float(best_tau),
        "threshold_is_inf": bool(np.isinf(best_tau)),
        "val_best_sum_mae": float(best_sum_mae),
        "num_candidates": int(len(candidates)),
        "num_unique_schedules": int(len(seen_mask_signatures)),
        "num_val_blocks": int(len(val_blocks)),
    }


# ---------------------------------------------------------------------------
# Metrics & gate verdict
# ---------------------------------------------------------------------------
def compute_trace_metrics(
    trace: StrategyTrace,
    quota: int,
    block_len: int,
    row_selector: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute canonical M19 metrics on a trace (optionally filtered by ``row_selector``)."""
    if row_selector is not None:
        sel = np.asarray(row_selector, dtype=bool)
        preds = trace.preds[sel]
        targets = trace.targets[sel]
        b0 = trace.b0_preds[sel]
        stale = trace.staleness[sel]
        upload_mask = trace.upload_mask[sel]
    else:
        preds = trace.preds
        targets = trace.targets
        b0 = trace.b0_preds
        stale = trace.staleness
        upload_mask = trace.upload_mask

    num_rows = int(len(preds))
    if num_rows == 0:
        raise ValueError("Cannot compute metrics on an empty selection.")
    num_blocks = num_rows // block_len

    s_mae = [float(np.mean(np.abs(preds[:, i] - targets[:, i]))) for i in range(5)]
    sum_mae_visible = float(s_mae[2] + s_mae[3] + s_mae[4])
    total_mae = float(np.mean(np.abs(preds.sum(axis=1) - targets.sum(axis=1))))

    unseen_diff = np.abs(preds[:, :2] - b0[:, :2])
    unseen_max_abs_diff = float(np.max(unseen_diff))
    unseen_sum_max_abs_diff = float(np.max(np.abs(preds[:, :2].sum(axis=1) - b0[:, :2].sum(axis=1))))

    uploaded_per_cam = int(upload_mask.sum())
    expected_uploaded_per_cam = int(num_blocks * quota)

    return {
        "sum_mae_visible": sum_mae_visible,
        "s1_mae": s_mae[0],
        "s2_mae": s_mae[1],
        "s3_mae": s_mae[2],
        "s4_mae": s_mae[3],
        "s5_mae": s_mae[4],
        "total_mae": total_mae,
        "unseen_max_abs_diff": unseen_max_abs_diff,
        "unseen_sum_max_abs_diff": unseen_sum_max_abs_diff,
        "staleness_p95": float(np.percentile(stale, 95)),
        "staleness_mean": float(np.mean(stale)),
        "staleness_max": int(np.max(stale)),
        "num_blocks": int(num_blocks),
        "num_rows": int(num_rows),
        "uploaded_steps": uploaded_per_cam,
        "expected_uploaded_steps": expected_uploaded_per_cam,
        "exact_quota_ok": bool(uploaded_per_cam == expected_uploaded_per_cam),
        "total_uploaded_frames_3cam": int(uploaded_per_cam * 3),
        "full_rate_frames_3cam": int(num_rows * 3),
        "frame_reduction_pct": float(100.0 * (1.0 - (uploaded_per_cam / max(num_rows, 1)))),
    }


def _aggregate_random_metrics(per_seed_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not per_seed_metrics:
        raise ValueError("per_seed_metrics must be non-empty.")
    scalar_keys = (
        "sum_mae_visible",
        "s1_mae",
        "s2_mae",
        "s3_mae",
        "s4_mae",
        "s5_mae",
        "total_mae",
        "unseen_max_abs_diff",
        "unseen_sum_max_abs_diff",
        "staleness_p95",
        "staleness_mean",
        "staleness_max",
    )
    out: Dict[str, Any] = {
        "num_seeds": len(per_seed_metrics),
        "num_blocks": per_seed_metrics[0]["num_blocks"],
        "num_rows": per_seed_metrics[0]["num_rows"],
        "uploaded_steps": per_seed_metrics[0]["uploaded_steps"],
        "expected_uploaded_steps": per_seed_metrics[0]["expected_uploaded_steps"],
        "exact_quota_ok": all(bool(m["exact_quota_ok"]) for m in per_seed_metrics),
        "total_uploaded_frames_3cam": per_seed_metrics[0]["total_uploaded_frames_3cam"],
        "full_rate_frames_3cam": per_seed_metrics[0]["full_rate_frames_3cam"],
        "frame_reduction_pct": per_seed_metrics[0]["frame_reduction_pct"],
    }
    for k in scalar_keys:
        vals = np.asarray([float(m[k]) for m in per_seed_metrics], dtype=np.float64)
        out[k] = float(vals.mean())
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    return out


def _compute_relative_improvements(metrics_by_strategy: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    spatial = metrics_by_strategy["spatial_l1_trigger"]["sum_mae_visible"]
    uniform = metrics_by_strategy["uniform"]["sum_mae_visible"]
    wifi_tot = metrics_by_strategy["wifi_total_trigger"]["sum_mae_visible"]
    rand_mean = metrics_by_strategy["random"]["sum_mae_visible"]

    def _pct(baseline: float, candidate: float) -> float:
        return float(100.0 * (baseline - candidate) / max(baseline, 1e-12))

    return {
        "improv_vs_uniform_pct": _pct(uniform, spatial),
        "improv_vs_wifi_total_pct": _pct(wifi_tot, spatial),
        "improv_vs_random_mean_pct": _pct(rand_mean, spatial),
    }


def compute_gate_verdict(
    test_aggregated: Dict[str, Any],
    exact_quota_ok: bool,
    unseen_max_abs_diff: float,
) -> Tuple[str, str]:
    """Return ``(gate_status, gate_reason)`` in ``{'green', 'yellow', 'red'}``."""
    tol = float(GATE_CRITERIA["unseen_max_abs_diff_tol"])
    if not exact_quota_ok:
        return "red", "Exact quota invariant violated."
    if unseen_max_abs_diff >= tol:
        return "red", f"Unseen S1/S2 invariance violated: max_abs_diff={unseen_max_abs_diff:.3e} >= {tol:.1e}."

    imp = test_aggregated["relative_improvements"]
    vs_u = float(imp["improv_vs_uniform_pct"])
    vs_t = float(imp["improv_vs_wifi_total_pct"])

    if (
        vs_u >= float(GATE_CRITERIA["green_min_improv_vs_uniform_pct"])
        and vs_t >= float(GATE_CRITERIA["green_min_improv_vs_wifi_total_pct"])
    ):
        return (
            "green",
            f"spatial_l1_trigger beats uniform by {vs_u:+.2f}% and wifi_total_trigger by {vs_t:+.2f}% "
            f"with exact quota and zero unseen drift.",
        )
    if (
        vs_u > float(GATE_CRITERIA["yellow_min_improv_vs_uniform_pct"])
        and vs_t >= float(GATE_CRITERIA["yellow_min_improv_vs_wifi_total_pct"])
    ):
        return (
            "yellow",
            f"Modest/mixed gain: vs uniform {vs_u:+.2f}%, vs wifi_total_trigger {vs_t:+.2f}% "
            f"(invariants pass).",
        )
    return (
        "red",
        f"Did not outperform baselines cleanly: vs uniform {vs_u:+.2f}%, vs wifi_total_trigger {vs_t:+.2f}%.",
    )


def _evaluate_split(
    split_name: str,
    blocks: Sequence[ReplayBlock],
    smoothed_grid: np.ndarray,
    video_preds_3: np.ndarray,
    b0_preds_5: np.ndarray,
    gt_5: np.ndarray,
    gt_total_raw: np.ndarray,
    offsets: Sequence[int],
    block_len: int,
    quota: int,
    tau_spatial: float,
    tau_total: float,
    cooldown: int,
    random_seeds: int,
    base_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, StrategyTrace]]:
    traces: Dict[str, StrategyTrace] = {}
    for strategy, thresh in (
        ("spatial_l1_trigger", tau_spatial),
        ("wifi_total_trigger", tau_total),
        ("uniform", None),
    ):
        masks = compute_block_schedules(
            strategy=strategy,
            smoothed_grid=smoothed_grid,
            blocks=blocks,
            quota=quota,
            threshold=thresh,
            cooldown=cooldown,
        )
        traces[strategy] = replay_blocks(
            strategy=strategy,
            blocks=blocks,
            block_masks=masks,
            video_preds_3=video_preds_3,
            b0_preds_5=b0_preds_5,
            gt_5=gt_5,
            gt_total_raw=gt_total_raw,
        )

    random_traces_seed_metrics_agg: List[Dict[str, Any]] = []
    random_traces_seed_metrics_off: Dict[int, List[Dict[str, Any]]] = {int(o): [] for o in offsets}
    random_seed0_trace: Optional[StrategyTrace] = None

    for s_idx in range(random_seeds):
        rng = np.random.default_rng(base_seed + s_idx)
        r_masks = compute_block_schedules(
            strategy="random",
            smoothed_grid=smoothed_grid,
            blocks=blocks,
            quota=quota,
            cooldown=0,
            rng=rng,
        )
        r_trace = replay_blocks(
            strategy="random",
            blocks=blocks,
            block_masks=r_masks,
            video_preds_3=video_preds_3,
            b0_preds_5=b0_preds_5,
            gt_5=gt_5,
            gt_total_raw=gt_total_raw,
        )
        if s_idx == 0:
            random_seed0_trace = r_trace
        random_traces_seed_metrics_agg.append(compute_trace_metrics(r_trace, quota, block_len))
        for off in offsets:
            sel = r_trace.offsets_per_row == int(off)
            random_traces_seed_metrics_off[int(off)].append(
                compute_trace_metrics(r_trace, quota, block_len, row_selector=sel)
            )

    assert random_seed0_trace is not None
    traces["random_seed0"] = random_seed0_trace

    agg_by_strat: Dict[str, Dict[str, Any]] = {
        s: compute_trace_metrics(traces[s], quota, block_len)
        for s in ("spatial_l1_trigger", "wifi_total_trigger", "uniform")
    }
    agg_by_strat["random"] = _aggregate_random_metrics(random_traces_seed_metrics_agg)
    agg_block = {
        "strategies": agg_by_strat,
        "relative_improvements": _compute_relative_improvements(agg_by_strat),
    }

    per_offset: Dict[str, Any] = {}
    for off in offsets:
        off_i = int(off)
        by_strat: Dict[str, Dict[str, Any]] = {}
        for s in ("spatial_l1_trigger", "wifi_total_trigger", "uniform"):
            sel = traces[s].offsets_per_row == off_i
            by_strat[s] = compute_trace_metrics(traces[s], quota, block_len, row_selector=sel)
        by_strat["random"] = _aggregate_random_metrics(random_traces_seed_metrics_off[off_i])
        per_offset[str(off_i)] = {
            "strategies": by_strat,
            "relative_improvements": _compute_relative_improvements(by_strat),
        }

    return {"split": split_name, "aggregated": agg_block, "per_offset": per_offset}, traces


def run_m19_replay(
    bs1_path: Union[str, Path],
    video_preds_npz: Union[str, Path],
    b0_preds_npz: Union[str, Path],
    gt_path: Union[str, Path],
    output_dir: Union[str, Path],
    block_len: int = 60,
    quota: int = 6,
    offsets: Union[str, Sequence[int]] = (0, 20, 40),
    random_seeds: int = 30,
    seed: int = 0,
    smooth_k: int = 1,
    cooldown: int = 0,
    video_zone_order: Optional[Union[str, Sequence[int]]] = None,
    num_threshold_quantiles: int = 101,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full M19 / A_7 offline replay and write ``m19_results.json`` and ``m19_traces.npz``."""
    _validate_schedule_params(block_len, quota, cooldown)
    if smooth_k < 1:
        raise ValueError(f"smooth_k must be >= 1, got {smooth_k}")
    if random_seeds < 1:
        raise ValueError(f"random_seeds must be >= 1, got {random_seeds}")

    offset_list = parse_offsets(offsets)
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    segments = get_protocol_b_segments()

    val_blocks = partition_complete_blocks(segments["val"], block_len=block_len, offsets=offset_list)
    test_blocks = partition_complete_blocks(segments["test"], block_len=block_len, offsets=offset_list)
    if not val_blocks:
        raise ValueError(
            f"No complete val blocks of length {block_len} for offsets {offset_list} in segments {segments['val']}."
        )
    if not test_blocks:
        raise ValueError(
            f"No complete test blocks of length {block_len} for offsets {offset_list} in segments {segments['test']}."
        )

    wifi_raw = load_wifi_bs1(bs1_path)
    grid_raw = downsample_wifi_to_grid(wifi_raw)
    # Smooth val and test strictly separately — guard/other-split frames remain NaN.
    grid_val = smooth_wifi_grid_segments(grid_raw, segments["val"], smooth_k=smooth_k)
    grid_test = smooth_wifi_grid_segments(grid_raw, segments["test"], smooth_k=smooth_k)

    gt_5, gt_total_raw = load_gt_counts(gt_path)
    video_preds_3, video_meta = load_video_preds(
        video_preds_npz, va_idx=va_idx, te_idx=te_idx, zone_order=video_zone_order
    )
    b0_preds_5, b0_meta = load_b0_preds(b0_preds_npz, va_idx=va_idx, te_idx=te_idx)

    # Strict zero-leakage threshold selection on Protocol B val ONLY.
    tau_spatial_info = select_threshold_on_val(
        smoothed_grid_val=grid_val,
        val_blocks=val_blocks,
        video_preds_3=video_preds_3,
        b0_preds_5=b0_preds_5,
        gt_5=gt_5,
        gt_total_raw=gt_total_raw,
        quota=quota,
        metric="spatial_l1",
        cooldown=cooldown,
        num_quantiles=num_threshold_quantiles,
    )
    tau_total_info = select_threshold_on_val(
        smoothed_grid_val=grid_val,
        val_blocks=val_blocks,
        video_preds_3=video_preds_3,
        b0_preds_5=b0_preds_5,
        gt_5=gt_5,
        gt_total_raw=gt_total_raw,
        quota=quota,
        metric="wifi_total",
        cooldown=cooldown,
        num_quantiles=num_threshold_quantiles,
    )

    tau_spatial = (
        float("inf") if tau_spatial_info["threshold_is_inf"] else float(tau_spatial_info["threshold"])
    )
    tau_total = (
        float("inf") if tau_total_info["threshold_is_inf"] else float(tau_total_info["threshold"])
    )

    val_metrics, _ = _evaluate_split(
        split_name="val",
        blocks=val_blocks,
        smoothed_grid=grid_val,
        video_preds_3=video_preds_3,
        b0_preds_5=b0_preds_5,
        gt_5=gt_5,
        gt_total_raw=gt_total_raw,
        offsets=offset_list,
        block_len=block_len,
        quota=quota,
        tau_spatial=tau_spatial,
        tau_total=tau_total,
        cooldown=cooldown,
        random_seeds=random_seeds,
        base_seed=seed,
    )
    test_metrics, test_traces = _evaluate_split(
        split_name="test",
        blocks=test_blocks,
        smoothed_grid=grid_test,
        video_preds_3=video_preds_3,
        b0_preds_5=b0_preds_5,
        gt_5=gt_5,
        gt_total_raw=gt_total_raw,
        offsets=offset_list,
        block_len=block_len,
        quota=quota,
        tau_spatial=tau_spatial,
        tau_total=tau_total,
        cooldown=cooldown,
        random_seeds=random_seeds,
        base_seed=seed,
    )

    all_exact_quota_ok = all(
        bool(val_metrics["aggregated"]["strategies"][s]["exact_quota_ok"])
        and bool(test_metrics["aggregated"]["strategies"][s]["exact_quota_ok"])
        for s in STRATEGIES
    )
    max_unseen_diff = max(
        max(
            float(val_metrics["aggregated"]["strategies"][s]["unseen_max_abs_diff"]),
            float(test_metrics["aggregated"]["strategies"][s]["unseen_max_abs_diff"]),
        )
        for s in STRATEGIES
    )
    gate_status, gate_reason = compute_gate_verdict(
        test_metrics["aggregated"],
        exact_quota_ok=all_exact_quota_ok,
        unseen_max_abs_diff=max_unseen_diff,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_json_path = out_dir / "m19_results.json"
    traces_npz_path = out_dir / "m19_traces.npz"

    primary = test_traces["spatial_l1_trigger"]
    np.savez(
        traces_npz_path,
        # Canonical repo .npz prediction contract (primary strategy on test)
        preds=primary.preds,
        targets=primary.targets,
        gt_total_raw=primary.gt_total_raw,
        indices=primary.indices,
        seen_cameras=np.asarray(SEEN_CAMERAS_VIDEO_LIST_ORDER, dtype=np.int64),
        unseen_indices=np.asarray(UNSEEN_ZONE_INDICES, dtype=np.int64),
        # Detailed M19 trace arrays
        offsets_per_row=primary.offsets_per_row,
        block_ids_per_row=primary.block_ids_per_row,
        spatial_l1_upload_mask=primary.upload_mask,
        spatial_l1_staleness=primary.staleness,
        wifi_total_preds=test_traces["wifi_total_trigger"].preds,
        wifi_total_upload_mask=test_traces["wifi_total_trigger"].upload_mask,
        wifi_total_staleness=test_traces["wifi_total_trigger"].staleness,
        uniform_preds=test_traces["uniform"].preds,
        uniform_upload_mask=test_traces["uniform"].upload_mask,
        uniform_staleness=test_traces["uniform"].staleness,
        random_seed0_preds=test_traces["random_seed0"].preds,
        random_seed0_upload_mask=test_traces["random_seed0"].upload_mask,
        random_seed0_staleness=test_traces["random_seed0"].staleness,
        test_block_indices=primary.block_indices,
        test_block_offsets=primary.block_offsets,
        spatial_l1_block_masks=primary.block_masks,
        wifi_total_block_masks=test_traces["wifi_total_trigger"].block_masks,
        uniform_block_masks=test_traces["uniform"].block_masks,
        random_seed0_block_masks=test_traces["random_seed0"].block_masks,
        locked_tau=np.asarray([tau_spatial], dtype=np.float64),
        locked_tau_total=np.asarray([tau_total], dtype=np.float64),
    )

    git_commit = get_git_commit(cwd=repo_root)
    results: Dict[str, Any] = {
        "experiment": "M19_A7_wifi_spatial_trigger",
        "seed": int(seed),
        "split_protocol": SPLIT_PROTOCOL,
        "git_commit": git_commit,
        "evaluation_type": "real_gt",
        "cli_args": {
            "bs1_path": str(bs1_path),
            "video_preds_npz": str(video_preds_npz),
            "b0_preds_npz": str(b0_preds_npz),
            "gt_path": str(gt_path),
            "output_dir": str(out_dir),
            "block_len": int(block_len),
            "quota": int(quota),
            "offsets": offset_list,
            "random_seeds": int(random_seeds),
            "seed": int(seed),
            "smooth_k": int(smooth_k),
            "cooldown": int(cooldown),
            "video_zone_order": _parse_zone_order_arg(video_zone_order),
        },
        "protocol_b": {
            "total_timesteps": TOTAL_TIMESTEPS,
            "block_size": BLOCK_SIZE,
            "num_blocks": NUM_BLOCKS,
            "train_blocks": list(PROTOCOL_B_TRAIN_BLOCKS),
            "val_blocks": list(PROTOCOL_B_VAL_BLOCKS),
            "test_blocks": list(PROTOCOL_B_TEST_BLOCKS),
            "guard_blocks": list(PROTOCOL_B_GUARD_BLOCKS),
            "segments": {
                k: [[s, e] for s, e in v] for k, v in segments.items()
            },
            "num_val_samples": int(len(va_idx)),
            "num_test_samples": int(len(te_idx)),
            "num_train_samples": int(len(tr_idx)),
            "num_val_complete_blocks": int(len(val_blocks)),
            "num_test_complete_blocks": int(len(test_blocks)),
        },
        "zone_mapping": {
            "video_list": list(VIDEO_LIST_DEFAULT),
            "seen_cameras_video_list_order": list(SEEN_CAMERAS_VIDEO_LIST_ORDER),
            "visible_zone_order": list(VISIBLE_ZONE_ORDER),
            "visible_zone_indices_0based": list(VISIBLE_ZONE_INDICES),
            "unseen_zone_indices_0based": list(UNSEEN_ZONE_INDICES),
            "video_preds_meta": video_meta,
            "b0_preds_meta": b0_meta,
        },
        "locked_thresholds": {
            "selection_split": "val",
            "tau": tau_spatial_info["threshold"],
            "tau_is_inf": tau_spatial_info["threshold_is_inf"],
            "tau_total": tau_total_info["threshold"],
            "tau_total_is_inf": tau_total_info["threshold_is_inf"],
            "spatial_l1_selection": tau_spatial_info,
            "wifi_total_selection": tau_total_info,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "invariants": {
            "exact_quota_ok": all_exact_quota_ok,
            "max_abs_diff_unseen": max_unseen_diff,
            "unseen_invariance_ok": bool(max_unseen_diff < float(GATE_CRITERIA["unseen_max_abs_diff_tol"])),
            "no_cross_gap_blocks_ok": all(
                bool(np.all(np.diff(b.indices) == 1) and len(b.indices) == block_len)
                for b in (list(val_blocks) + list(test_blocks))
            ),
        },
        "gate_criteria": GATE_CRITERIA,
        "gate_status": gate_status,
        "gate_reason": gate_reason,
        "artifacts": {
            "results_json": str(results_json_path),
            "traces_npz": str(traces_npz_path),
        },
    }
    results_json_path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    return results
