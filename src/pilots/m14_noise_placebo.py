"""M14 / A_2 shared sliding-window Gaussian noise placebo experiment.

Tests whether a K-second sliding-window transform shared across train/test splits
induces spurious crowd-counting gains from pure i.i.d. Gaussian noise under:
  1. ``proto_a_k60``: Protocol A (``legacy_swap``) + ``K = 60`` (leaking overlap)
  2. ``proto_b_k60``: Protocol B (``contiguous_guard``) + ``K = 60`` (null control)
  3. ``proto_a_k1``:  Protocol A (``legacy_swap``) + ``K = 1`` (null control)

Pure CPU, zero author checkpoints, zero hardcoded machine paths.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import scipy.io as scio
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.spatial.distance import cdist

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    PROTOCOL_B_GUARD_BLOCKS,
    PROTOCOL_B_TEST_BLOCKS,
    PROTOCOL_B_TRAIN_BLOCKS,
    PROTOCOL_B_VAL_BLOCKS,
    TOTAL_TIMESTEPS,
    get_protocol_b_splits,
    load_split_indices,
    reconstruct_full_video,
)

__all__ = [
    "BLOCK_SIZE",
    "NUM_BLOCKS",
    "PROTOCOL_B_GUARD_BLOCKS",
    "PROTOCOL_B_TEST_BLOCKS",
    "PROTOCOL_B_TRAIN_BLOCKS",
    "PROTOCOL_B_VAL_BLOCKS",
    "TOTAL_TIMESTEPS",
    "build_shared_second_buckets",
    "compute_shared_second_stats",
    "compute_verdict",
    "generate_paired_noise_streams",
    "generate_sliding_window_noise",
    "get_git_commit",
    "load_gt_counts",
    "load_protocol_a_split",
    "load_real_wifi_features",
    "load_visual_features",
    "load_visual_features_with_mode",
    "run_m14_suite",
    "run_single_experiment",
    "save_experiment_npz",
    "standardize_by_train",
    "summarize_paired_deltas",
]

DEFAULT_CAMERA_IDS = (3, 4, 5)
DEFAULT_UNSEEN_INDICES = (0, 1)  # S1, S2 (0-based)
DEFAULT_NOISE_DIM = 32
DEFAULT_ALPHA_NOISE = 1.0
DEFAULT_K_NEIGHBORS = 5
DEFAULT_N_SEEDS = 30
DEFAULT_SEED_OFFSET = 0
STD_FLOOR = 1e-8

EXPERIMENT_SPECS: Tuple[Dict[str, Any], ...] = (
    {"name": "proto_a_k60", "split_protocol": "legacy_swap", "window_k": 60},
    {"name": "proto_b_k60", "split_protocol": "contiguous_guard", "window_k": 60},
    {"name": "proto_a_k1", "split_protocol": "legacy_swap", "window_k": 1},
)


def get_git_commit(cwd: Optional[Union[str, Path]] = None) -> str:
    """Return current HEAD commit SHA or ``'unknown'`` if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return "unknown"


def _natural_sort_key(path: Path) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def load_gt_counts(
    gt_path: Union[str, Path],
    total_timesteps: Optional[int] = TOTAL_TIMESTEPS,
) -> np.ndarray:
    """Load ``gt_counts.mat`` (scipy v5 or HDF5 v7.3) with shape ``(T, 6)`` and verify sum invariant."""
    gt_path = Path(gt_path)
    if not gt_path.exists():
        raise FileNotFoundError(f"gt_counts file not found: {gt_path}")

    raw: Optional[np.ndarray] = None
    try:
        mat = scio.loadmat(str(gt_path))
        if "gt_counts" not in mat:
            raise KeyError(f"'gt_counts' key not found in {gt_path}; keys={list(mat.keys())}")
        raw = np.asarray(mat["gt_counts"])
    except NotImplementedError:
        with h5py.File(str(gt_path), "r") as f:
            if "gt_counts" not in f:
                raise KeyError(f"'gt_counts' key not found in HDF5 {gt_path}; keys={list(f.keys())}")
            raw = np.asarray(f["gt_counts"])
            if raw.ndim == 2 and raw.shape[0] == 6 and raw.shape[1] != 6:
                raw = raw.T

    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Expected gt_counts with shape (T, >=6), got {raw.shape}")
    if total_timesteps is not None and raw.shape[0] != total_timesteps:
        raise ValueError(
            f"Expected gt_counts with {total_timesteps} rows, got shape {raw.shape}"
        )

    raw_6 = raw[:, :6].astype(np.float64)
    if not np.all(np.isfinite(raw_6)):
        raise ValueError("Non-finite values detected in gt_counts.")
    if not np.allclose(raw_6[:, :5].sum(axis=1), raw_6[:, 5], atol=1e-6, rtol=0.0):
        raise AssertionError("GT invariant violated: sum(gt_counts[:, :5]) != gt_counts[:, 5]")
    return raw_6


def load_protocol_a_split(split_mat_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load Protocol A (``legacy_swap``) indices reusing ``fusion_datamodule.load_split_indices``."""
    path = Path(split_mat_path)
    if not path.exists():
        raise FileNotFoundError(f"Split MAT file not found: {path}")
    return load_split_indices(str(path))


def _ensure_vis_6d(arr: np.ndarray, total_timesteps: Optional[int]) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D visual feature array, got shape {arr.shape}")
    if total_timesteps is not None and arr.shape[0] != total_timesteps:
        raise ValueError(
            f"Expected visual features with {total_timesteps} rows, got shape {arr.shape}"
        )
    if arr.shape[1] == 3:
        diff1 = np.zeros_like(arr, dtype=np.float64)
        diff1[1:] = arr[1:] - arr[:-1]
        out = np.concatenate([arr, diff1], axis=1)
    elif arr.shape[1] == 6:
        out = arr.copy()
    else:
        raise ValueError(
            f"Expected visual features with 3 ([fg]) or 6 ([fg, diff1]) columns, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values detected in visual features.")
    return out


def _compute_fg_fraction_from_dir(mask_dir: Path, camera_ids: Sequence[int]) -> np.ndarray:
    """Compute unsupervised per-frame foreground pixel fraction from a mask directory."""
    per_cam: List[np.ndarray] = []
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    for cam_id in camera_ids:
        candidates = [
            mask_dir / f"video{cam_id}",
            mask_dir / f"V{cam_id}",
            mask_dir / f"v{cam_id}",
            mask_dir / f"cam{cam_id}",
            mask_dir / str(cam_id),
        ]
        cam_dir = next((c for c in candidates if c.is_dir()), None)
        if cam_dir is not None:
            npy_files = sorted(cam_dir.glob("*.npy"), key=_natural_sort_key)
            if len(npy_files) == 1:
                masks = np.asarray(np.load(npy_files[0]))
                frac = (masks > 0).reshape(masks.shape[0], -1).mean(axis=1).astype(np.float64)
                per_cam.append(frac)
                continue
            if len(npy_files) > 1:
                fracs = [float((np.load(p) > 0).mean()) for p in npy_files]
                per_cam.append(np.asarray(fracs, dtype=np.float64))
                continue

            img_files = sorted(
                [p for p in cam_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts],
                key=_natural_sort_key,
            )
            if img_files:
                try:
                    from PIL import Image
                except ImportError as exc:
                    raise ImportError(
                        "Pillow is required to load image foreground masks from directory."
                    ) from exc
                fracs = []
                for p in img_files:
                    with Image.open(p) as im:
                        arr = np.asarray(im.convert("L"))
                    fracs.append(float((arr > 0).mean()))
                per_cam.append(np.asarray(fracs, dtype=np.float64))
                continue

        # Fallback: single .npy file directly under mask_dir matching camera id
        direct_npy = next(
            (
                mask_dir / name
                for name in (
                    f"video{cam_id}.npy",
                    f"v{cam_id}.npy",
                    f"V{cam_id}.npy",
                    f"fg_video{cam_id}.npy",
                )
                if (mask_dir / name).is_file()
            ),
            None,
        )
        if direct_npy is not None:
            masks = np.asarray(np.load(direct_npy))
            frac = (masks > 0).reshape(masks.shape[0], -1).mean(axis=1).astype(np.float64)
            per_cam.append(frac)
            continue

        raise FileNotFoundError(
            f"Could not locate foreground masks for camera {cam_id} inside {mask_dir}."
        )

    return np.stack(per_cam, axis=1)


def _compute_mean_intensity_from_pt_dir(
    pt_dir: Path,
    camera_ids: Sequence[int],
    split_mat_path: Optional[Union[str, Path]],
) -> np.ndarray:
    """Compute unsupervised per-frame mean intensity from ``crop_video*.pt`` tensors."""
    import torch

    per_cam: List[np.ndarray] = []
    trainidx: Optional[np.ndarray] = None
    testidx: Optional[np.ndarray] = None

    for cam_id in camera_ids:
        tr_file = pt_dir / f"crop_video{cam_id}_80x160_train.pt"
        te_file = pt_dir / f"crop_video{cam_id}_80x160_test.pt"
        if tr_file.is_file() and te_file.is_file():
            if split_mat_path is None:
                raise ValueError(
                    "split_mat_path is required to reconstruct crop_video*_{train,test}.pt "
                    "in true chronological order."
                )
            if trainidx is None or testidx is None:
                trainidx, testidx = load_protocol_a_split(split_mat_path)
            full = reconstruct_full_video(str(pt_dir), "crop", int(cam_id), trainidx, testidx)
        else:
            full_matches = sorted(pt_dir.glob(f"crop_video{cam_id}*.pt"))
            if not full_matches:
                raise FileNotFoundError(
                    f"Could not locate crop_video{cam_id}*.pt inside {pt_dir}."
                )
            full = np.asarray(torch.load(full_matches[0], map_location="cpu", weights_only=False))

        flat = full.astype(np.float64).reshape(full.shape[0], -1)
        per_cam.append(flat.mean(axis=1))

    return np.stack(per_cam, axis=1)


def load_visual_features_with_mode(
    vis_features_path: Union[str, Path],
    camera_ids: Sequence[int] = DEFAULT_CAMERA_IDS,
    total_timesteps: Optional[int] = TOTAL_TIMESTEPS,
    split_mat_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, str]:
    """Load or extract unsupervised visual features ``(T, 6)`` = ``[f_c, df_c]`` and resolved mode.

    Returns ``(features, vis_feature_mode)`` where ``vis_feature_mode`` explicitly distinguishes
    foreground-mask pixel fraction vs. ``crop_video*.pt`` frame mean intensity vs. pre-extracted inputs.
    """
    path = Path(vis_features_path)
    if not path.exists():
        raise FileNotFoundError(f"Visual features path not found: {path}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(str(path))
        elif suffix == ".npz":
            with np.load(str(path)) as npz:
                for key in ("features", "vis_features", "X"):
                    if key in npz:
                        arr = npz[key]
                        break
                else:
                    if not npz.files:
                        raise ValueError(f"Empty NPZ archive: {path}")
                    arr = npz[npz.files[0]]
        else:
            raise ValueError(f"Unsupported visual features file format: {path}")
        feats = _ensure_vis_6d(arr, total_timesteps=total_timesteps)
        mode = (
            "preextracted_fg_frac_and_diff1"
            if np.asarray(arr).ndim == 2 and np.asarray(arr).shape[1] == 6
            else "preextracted_fg_frac_plus_computed_diff1"
        )
        return feats, mode

    # Directory input: check 5-foregroundmask/ first, then crop_video*.pt, then direct mask dir
    fg_subdir = path / "5-foregroundmask"
    if fg_subdir.is_dir():
        f_3d = _compute_fg_fraction_from_dir(fg_subdir, camera_ids)
        return (
            _ensure_vis_6d(f_3d, total_timesteps=total_timesteps),
            "foreground_mask_pixel_fraction_plus_diff1",
        )

    if any(path.glob("crop_video*.pt")):
        f_3d = _compute_mean_intensity_from_pt_dir(path, camera_ids, split_mat_path=split_mat_path)
        return (
            _ensure_vis_6d(f_3d, total_timesteps=total_timesteps),
            "crop_video_mean_intensity_plus_diff1",
        )

    f_3d = _compute_fg_fraction_from_dir(path, camera_ids)
    return (
        _ensure_vis_6d(f_3d, total_timesteps=total_timesteps),
        "foreground_mask_pixel_fraction_plus_diff1",
    )


def load_visual_features(
    vis_features_path: Union[str, Path],
    camera_ids: Sequence[int] = DEFAULT_CAMERA_IDS,
    total_timesteps: Optional[int] = TOTAL_TIMESTEPS,
    split_mat_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Load or extract unsupervised visual features ``(T, 6)`` = ``[f_c, df_c]`` for V3/V4/V5."""
    feats, _mode = load_visual_features_with_mode(
        vis_features_path,
        camera_ids=camera_ids,
        total_timesteps=total_timesteps,
        split_mat_path=split_mat_path,
    )
    return feats


def load_real_wifi_features(
    real_wifi_path: Union[str, Path],
    total_timesteps: Optional[int] = TOTAL_TIMESTEPS,
) -> np.ndarray:
    """Load real WiFi features as ``(T, 28)`` (block-summing ``(T, 140, 80)`` by ``20x20``)."""
    path = Path(real_wifi_path)
    if not path.exists():
        raise FileNotFoundError(f"Real WiFi features path not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(str(path))
    elif suffix == ".npz":
        with np.load(str(path)) as npz:
            for key in ("features", "wifi", "des_maps", "X"):
                if key in npz:
                    arr = npz[key]
                    break
            else:
                if not npz.files:
                    raise ValueError(f"Empty NPZ archive: {path}")
                arr = npz[npz.files[0]]
    elif suffix == ".mat":
        try:
            with h5py.File(str(path), "r") as f:
                key = "des_maps" if "des_maps" in f else next(iter(f.keys()))
                arr = np.transpose(f[key])
        except OSError:
            mat = scio.loadmat(str(path))
            for key in ("des_maps", "wifi", "features"):
                if key in mat:
                    arr = np.asarray(mat[key])
                    break
            else:
                data_keys = [k for k in mat.keys() if not k.startswith("__")]
                if not data_keys:
                    raise ValueError(f"No data arrays found in MAT file: {path}")
                arr = np.asarray(mat[data_keys[0]])
    else:
        raise ValueError(f"Unsupported real WiFi file format: {path}")

    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]

    if arr.ndim == 3 and arr.shape[1:] == (140, 80):
        t_len = arr.shape[0]
        arr = arr.reshape(t_len, 7, 20, 4, 20).sum(axis=(2, 4)).reshape(t_len, 28)
    elif arr.ndim == 2 and arr.shape[1] == 28:
        pass
    else:
        raise ValueError(
            f"Expected real WiFi array shaped (T, 28), (T, 140, 80), or (T, 1, 140, 80); "
            f"got {arr.shape}"
        )

    if total_timesteps is not None and arr.shape[0] != total_timesteps:
        raise ValueError(
            f"Expected real WiFi features with {total_timesteps} rows, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values detected in real WiFi features.")
    return arr


def standardize_by_train(
    x_train: np.ndarray,
    *x_evals: np.ndarray,
    std_floor: float = STD_FLOOR,
) -> Tuple[np.ndarray, ...]:
    """Standardize arrays strictly using ``x_train`` mean and std (with safe floor)."""
    x_train_f = np.asarray(x_train, dtype=np.float64)
    mean = np.mean(x_train_f, axis=0, keepdims=True)
    std = np.maximum(np.std(x_train_f, axis=0, keepdims=True), float(std_floor))
    outputs = [(x_train_f - mean) / std]
    for arr in x_evals:
        outputs.append((np.asarray(arr, dtype=np.float64) - mean) / std)
    return tuple(outputs)


def generate_sliding_window_noise(
    z_extended: np.ndarray,
    window_k: int,
) -> np.ndarray:
    """Apply exact length-``K`` sliding sum / ``sqrt(K)`` with ZERO boundary padding/reset.

    Given ``z_extended`` of shape ``(T + K - 1, D)``, returns ``X`` of shape ``(T, D)`` where
    ``X[t] = (1 / sqrt(K)) * sum_{j=0}^{K-1} z_extended[t + K - 1 - j] = sum(z_extended[t:t+K]) / sqrt(K)``.
    Every timestep ``t in [0..T-1]`` aggregates exactly ``K`` independent entries, so marginal
    variance is identically ``1.0`` at every timestep (including ``t = 0``).
    """
    z = np.asarray(z_extended, dtype=np.float64)
    k = int(window_k)
    if k < 1:
        raise ValueError(f"window_k must be >= 1, got {window_k}")
    if z.ndim != 2:
        raise ValueError(f"Expected 2D extended noise stream (T + K - 1, D), got {z.shape}")
    if z.shape[0] < k:
        raise ValueError(f"Extended noise length {z.shape[0]} < window_k {k}")
    if k == 1:
        return z.copy()
    # sliding_window_view over axis=0 produces shape (T, D, K)
    win = sliding_window_view(z, k, axis=0)
    return win.sum(axis=-1, dtype=np.float64) / np.sqrt(float(k))


def generate_paired_noise_streams(
    seed: int,
    total_timesteps: int,
    window_k: int,
    noise_dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic paired full-timeline noise streams for one seed.

    Returns ``(x_shared, x_indep_train, x_indep_val, x_indep_test)``, each shaped
    ``(total_timesteps, noise_dim)``. All four streams have identical marginal variance
    ``1.0`` and identical within-stream autocorrelation ``max(0, K - |h|) / K``.
    ``x_indep_*`` streams are mutually independent across splits.
    """
    ext_len = int(total_timesteps) + int(window_k) - 1
    d = int(noise_dim)
    ss = np.random.SeedSequence(int(seed))
    s_shared, s_tr, s_va, s_te = ss.spawn(4)

    x_shared = generate_sliding_window_noise(
        np.random.default_rng(s_shared).standard_normal((ext_len, d)), window_k
    )
    x_indep_tr = generate_sliding_window_noise(
        np.random.default_rng(s_tr).standard_normal((ext_len, d)), window_k
    )
    x_indep_va = generate_sliding_window_noise(
        np.random.default_rng(s_va).standard_normal((ext_len, d)), window_k
    )
    x_indep_te = generate_sliding_window_noise(
        np.random.default_rng(s_te).standard_normal((ext_len, d)), window_k
    )
    return x_shared, x_indep_tr, x_indep_va, x_indep_te


def compute_shared_second_stats(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    window_k: int,
) -> Dict[str, Any]:
    """Compute exact per-test-timestep shared raw seconds ``m(t)`` and causal train containment."""
    tr = np.asarray(train_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)
    k = int(window_k)

    # Pairwise distance matrix (N_te, N_tr): signed diff t_te - t_tr
    signed_diff = te[:, None] - tr[None, :]
    abs_diff = np.abs(signed_diff)

    # Symmetric overlap of length-K windows [t, t+K-1]: max(0, K - |t_te - t_tr|)
    pairwise_shared = np.maximum(0, k - abs_diff)
    m_per_test = pairwise_shared.max(axis=1).astype(np.int64)

    # Causal window [t_te - K + 1, t_te] contains at least one t_tr in train_idx
    contains_train = np.any((signed_diff >= 0) & (signed_diff < k), axis=1)

    return {
        "shared_raw_seconds": m_per_test,
        "contains_train_timestep": contains_train,
        "frac_contains_train_timestep": float(np.mean(contains_train)),
        "frac_shared_raw_seconds_pos": float(np.mean(m_per_test > 0)),
        "min_shared_seconds": int(np.min(m_per_test)) if len(m_per_test) else 0,
        "max_shared_seconds": int(np.max(m_per_test)) if len(m_per_test) else 0,
        "mean_shared_seconds": float(np.mean(m_per_test)) if len(m_per_test) else 0.0,
        "median_shared_seconds": float(np.median(m_per_test)) if len(m_per_test) else 0.0,
        "min_cross_split_gap": int(np.min(abs_diff)) if abs_diff.size else 0,
    }


def _make_bucket_edges(window_k: int) -> List[Tuple[str, int, int]]:
    k = int(window_k)
    if k <= 1:
        return [("0", 0, 0)]
    max_m = k - 1
    if max_m >= 46:
        return [
            ("0", 0, 0),
            ("1-15", 1, 15),
            ("16-30", 16, 30),
            ("31-45", 31, 45),
            (f"46-{max_m}", 46, max_m),
        ]
    # Compact dynamic binning for small K (e.g., synthetic tests)
    buckets: List[Tuple[str, int, int]] = [("0", 0, 0)]
    edges = np.linspace(1, max_m + 1, num=min(5, max_m + 1), dtype=int)
    edges = np.unique(edges)
    for lo, hi_excl in zip(edges[:-1], edges[1:]):
        hi = int(hi_excl) - 1
        lo = int(lo)
        label = str(lo) if lo == hi else f"{lo}-{hi}"
        buckets.append((label, lo, hi))
    return buckets


def _summarize_vector(vals: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_gain": float(med),
        "q25_gain": float(q25),
        "q75_gain": float(q75),
        "iqr_gain": float(q75 - q25),
        "mean_gain": float(np.mean(arr)),
        "std_gain": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n_pos": int(np.sum(arr > 0.0)),
        "n_neg": int(np.sum(arr < 0.0)),
        "n_zero": int(np.sum(arr == 0.0)),
        "n_seeds": int(len(arr)),
    }


def _safe_wilcoxon(deltas: np.ndarray, alternative: str) -> Dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0 or np.all(arr == 0.0):
        return {
            "statistic": 0.0,
            "pvalue": 1.0,
            "alternative": alternative,
            "degenerate_all_zero": True,
        }
    res = stats.wilcoxon(arr, zero_method="wilcox", alternative=alternative)
    return {
        "statistic": float(res.statistic),
        "pvalue": float(res.pvalue),
        "alternative": alternative,
        "degenerate_all_zero": False,
    }


def summarize_paired_deltas(
    shared_maes: np.ndarray,
    indep_maes: np.ndarray,
) -> Dict[str, Any]:
    """Summarize paired seed-level ``delta(s) = MAE_indep(s) - MAE_shared(s)`` with Wilcoxon tests."""
    s_arr = np.asarray(shared_maes, dtype=np.float64)
    i_arr = np.asarray(indep_maes, dtype=np.float64)
    if s_arr.shape != i_arr.shape or s_arr.ndim != 1:
        raise ValueError(
            f"Expected matching 1D arrays for shared_maes and indep_maes, got {s_arr.shape} vs {i_arr.shape}"
        )
    deltas = i_arr - s_arr
    summary = _summarize_vector(deltas)
    summary.update(
        {
            "shared_mae_mean": float(np.mean(s_arr)),
            "shared_mae_median": float(np.median(s_arr)),
            "indep_mae_mean": float(np.mean(i_arr)),
            "indep_mae_median": float(np.median(i_arr)),
            "wilcoxon_two_sided": _safe_wilcoxon(deltas, alternative="two-sided"),
            "wilcoxon_greater": _safe_wilcoxon(deltas, alternative="greater"),
            "per_seed_shared_mae": [float(x) for x in s_arr],
            "per_seed_indep_mae": [float(x) for x in i_arr],
            "per_seed_gain": [float(x) for x in deltas],
        }
    )
    return summary


def build_shared_second_buckets(
    shared_raw_seconds: np.ndarray,
    ae_shared_s12: np.ndarray,
    ae_indep_s12: np.ndarray,
    ae_shared_total: np.ndarray,
    ae_indep_total: np.ndarray,
    window_k: int,
) -> List[Dict[str, Any]]:
    """Compute per-bucket ``MAE_indep - MAE_shared`` across seeds for ``m(t)`` buckets."""
    m = np.asarray(shared_raw_seconds, dtype=np.int64)
    n_test = len(m)
    rows: List[Dict[str, Any]] = []

    for label, lo, hi in _make_bucket_edges(window_k):
        mask = (m >= lo) & (m <= hi)
        count = int(np.sum(mask))
        row: Dict[str, Any] = {
            "bucket": label,
            "m_min": int(lo),
            "m_max": int(hi),
            "count": count,
            "fraction": float(count / n_test) if n_test > 0 else 0.0,
        }
        if count == 0:
            row["s12"] = None
            row["total"] = None
        else:
            s_s12 = ae_shared_s12[:, mask].mean(axis=1)
            i_s12 = ae_indep_s12[:, mask].mean(axis=1)
            s_tot = ae_shared_total[:, mask].mean(axis=1)
            i_tot = ae_indep_total[:, mask].mean(axis=1)
            row["s12"] = {
                **_summarize_vector(i_s12 - s_s12),
                "shared_mean_mae": float(np.mean(s_s12)),
                "indep_mean_mae": float(np.mean(i_s12)),
            }
            row["total"] = {
                **_summarize_vector(i_tot - s_tot),
                "shared_mean_mae": float(np.mean(s_tot)),
                "indep_mean_mae": float(np.mean(i_tot)),
            }
        rows.append(row)
    return rows


def _fit_predict_knn_5zone(
    x_train: np.ndarray,
    y_train_5: np.ndarray,
    x_test: np.ndarray,
    k_neighbors: int,
) -> np.ndarray:
    """Exact pure-NumPy/SciPy uniform Euclidean k-NN regressor with stable tie-breaking."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)
    y_tr = np.asarray(y_train_5, dtype=np.float64)
    k = int(k_neighbors)
    if k < 1 or k > len(x_tr):
        raise ValueError(f"k_neighbors must be in [1, {len(x_tr)}], got {k_neighbors}")
    dists = cdist(x_te, x_tr, metric="euclidean")
    nn_idx = np.argsort(dists, axis=1, kind="mergesort")[:, :k]
    return np.mean(y_tr[nn_idx], axis=1, dtype=np.float64)


def _eval_targets(preds_5: np.ndarray, targets_5: np.ndarray) -> Dict[str, Any]:
    s12_pred = preds_5[:, 0] + preds_5[:, 1]
    s12_true = targets_5[:, 0] + targets_5[:, 1]
    tot_pred = preds_5.sum(axis=1)
    tot_true = targets_5.sum(axis=1)

    ae_s12 = np.abs(s12_pred - s12_true)
    ae_tot = np.abs(tot_pred - tot_true)
    return {
        "s12_mae": float(np.mean(ae_s12)),
        "total_mae": float(np.mean(ae_tot)),
        "ae_s12": ae_s12,
        "ae_total": ae_tot,
    }


def save_experiment_npz(
    npz_path: Union[str, Path],
    preds_shared_seeds: np.ndarray,
    preds_indep_seeds: np.ndarray,
    preds_video_only: np.ndarray,
    targets_5: np.ndarray,
    gt_total_raw: np.ndarray,
    indices: np.ndarray,
    shared_raw_seconds: np.ndarray,
    contains_train_timestep: np.ndarray,
    preds_real_wifi: Optional[np.ndarray] = None,
    seen_cameras: Sequence[int] = DEFAULT_CAMERA_IDS,
    unseen_indices: Sequence[int] = DEFAULT_UNSEEN_INDICES,
) -> str:
    """Save standard prediction archive including ``preds (N,5)``, ``targets (N,5)``, ``indices (N,)``."""
    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "preds": np.mean(preds_shared_seeds, axis=0).astype(np.float64),
        "preds_indep": np.mean(preds_indep_seeds, axis=0).astype(np.float64),
        "preds_video_only": np.asarray(preds_video_only, dtype=np.float64),
        "preds_shared_seeds": np.asarray(preds_shared_seeds, dtype=np.float64),
        "preds_indep_seeds": np.asarray(preds_indep_seeds, dtype=np.float64),
        "targets": np.asarray(targets_5, dtype=np.float64),
        "gt_total_raw": np.asarray(gt_total_raw, dtype=np.float64),
        "indices": np.asarray(indices, dtype=np.int64),
        "shared_raw_seconds": np.asarray(shared_raw_seconds, dtype=np.int64),
        "contains_train_timestep": np.asarray(contains_train_timestep, dtype=bool),
        "seen_cameras": np.asarray(list(seen_cameras), dtype=np.int64),
        "unseen_indices": np.asarray(list(unseen_indices), dtype=np.int64),
    }
    if preds_real_wifi is not None:
        payload["preds_real_wifi"] = np.asarray(preds_real_wifi, dtype=np.float64)
    np.savez(str(out_path), **payload)
    return str(out_path)


def run_single_experiment(
    name: str,
    split_protocol: str,
    window_k: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    gt_counts_6: np.ndarray,
    vis_features_6: np.ndarray,
    real_wifi_28: Optional[np.ndarray] = None,
    noise_dim: int = DEFAULT_NOISE_DIM,
    alpha_noise: float = DEFAULT_ALPHA_NOISE,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
    seeds: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run one paired-seed M14 placebo experiment and return ``(json_report, arrays)``."""
    total_timesteps = gt_counts_6.shape[0]
    if seeds is None:
        seeds_list = list(range(DEFAULT_N_SEEDS))
    else:
        seeds_list = [int(s) for s in seeds]
    if not seeds_list:
        raise ValueError("seeds must be non-empty.")

    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)

    y_tr = gt_counts_6[tr, :5].astype(np.float64)
    y_te = gt_counts_6[te, :5].astype(np.float64)
    gt_tot_te = gt_counts_6[te, 5].astype(np.float64)

    # Visual features standardized strictly using train_idx
    vis_tr_std, vis_te_std = standardize_by_train(vis_features_6[tr], vis_features_6[te])

    # Reference 1: video_only
    preds_vid = _fit_predict_knn_5zone(vis_tr_std, y_tr, vis_te_std, k_neighbors=k_neighbors)
    eval_vid = _eval_targets(preds_vid, y_te)
    video_only_report: Dict[str, Any] = {
        "s12_mae": eval_vid["s12_mae"],
        "total_mae": eval_vid["total_mae"],
    }

    # Reference 2: real_wifi (optional)
    preds_wifi: Optional[np.ndarray] = None
    real_wifi_report: Optional[Dict[str, Any]] = None
    if real_wifi_28 is not None:
        wifi_tr_std, wifi_te_std = standardize_by_train(real_wifi_28[tr], real_wifi_28[te])
        feat_wifi_tr = np.concatenate([vis_tr_std, float(alpha_noise) * wifi_tr_std], axis=1)
        feat_wifi_te = np.concatenate([vis_te_std, float(alpha_noise) * wifi_te_std], axis=1)
        preds_wifi = _fit_predict_knn_5zone(feat_wifi_tr, y_tr, feat_wifi_te, k_neighbors=k_neighbors)
        eval_wifi = _eval_targets(preds_wifi, y_te)
        real_wifi_report = {
            "s12_mae": eval_wifi["s12_mae"],
            "total_mae": eval_wifi["total_mae"],
            "gain_over_video_only_s12": float(eval_vid["s12_mae"] - eval_wifi["s12_mae"]),
            "gain_over_video_only_total": float(eval_vid["total_mae"] - eval_wifi["total_mae"]),
        }

    # Exact shared raw seconds statistics
    shared_stats = compute_shared_second_stats(tr, te, window_k=window_k)
    m_per_test = shared_stats["shared_raw_seconds"]
    contains_train = shared_stats["contains_train_timestep"]

    n_seeds = len(seeds_list)
    n_test = len(te)
    preds_shared_seeds = np.empty((n_seeds, n_test, 5), dtype=np.float64)
    preds_indep_seeds = np.empty((n_seeds, n_test, 5), dtype=np.float64)

    shared_s12_maes = np.empty(n_seeds, dtype=np.float64)
    indep_s12_maes = np.empty(n_seeds, dtype=np.float64)
    shared_tot_maes = np.empty(n_seeds, dtype=np.float64)
    indep_tot_maes = np.empty(n_seeds, dtype=np.float64)

    ae_shared_s12 = np.empty((n_seeds, n_test), dtype=np.float64)
    ae_indep_s12 = np.empty((n_seeds, n_test), dtype=np.float64)
    ae_shared_tot = np.empty((n_seeds, n_test), dtype=np.float64)
    ae_indep_tot = np.empty((n_seeds, n_test), dtype=np.float64)

    alpha = float(alpha_noise)
    for i, seed in enumerate(seeds_list):
        x_shared, x_indep_tr, _x_indep_va, x_indep_te = generate_paired_noise_streams(
            seed=seed,
            total_timesteps=total_timesteps,
            window_k=window_k,
            noise_dim=noise_dim,
        )

        # Shared noise standardized strictly using train_idx
        sh_tr_std, sh_te_std = standardize_by_train(x_shared[tr], x_shared[te])
        feat_sh_tr = np.concatenate([vis_tr_std, alpha * sh_tr_std], axis=1)
        feat_sh_te = np.concatenate([vis_te_std, alpha * sh_te_std], axis=1)
        p_sh = _fit_predict_knn_5zone(feat_sh_tr, y_tr, feat_sh_te, k_neighbors=k_neighbors)

        # Independent noise standardized strictly using indep train_idx
        in_tr_std, in_te_std = standardize_by_train(x_indep_tr[tr], x_indep_te[te])
        feat_in_tr = np.concatenate([vis_tr_std, alpha * in_tr_std], axis=1)
        feat_in_te = np.concatenate([vis_te_std, alpha * in_te_std], axis=1)
        p_in = _fit_predict_knn_5zone(feat_in_tr, y_tr, feat_in_te, k_neighbors=k_neighbors)

        preds_shared_seeds[i] = p_sh
        preds_indep_seeds[i] = p_in

        ev_sh = _eval_targets(p_sh, y_te)
        ev_in = _eval_targets(p_in, y_te)

        shared_s12_maes[i] = ev_sh["s12_mae"]
        indep_s12_maes[i] = ev_in["s12_mae"]
        shared_tot_maes[i] = ev_sh["total_mae"]
        indep_tot_maes[i] = ev_in["total_mae"]

        ae_shared_s12[i] = ev_sh["ae_s12"]
        ae_indep_s12[i] = ev_in["ae_s12"]
        ae_shared_tot[i] = ev_sh["ae_total"]
        ae_indep_tot[i] = ev_in["ae_total"]

    summary_s12 = summarize_paired_deltas(shared_s12_maes, indep_s12_maes)
    summary_tot = summarize_paired_deltas(shared_tot_maes, indep_tot_maes)

    # Commutativity audit check: mean-of-5zone-preds sums == scalar mean of S1+S2 / Total
    buckets = build_shared_second_buckets(
        shared_raw_seconds=m_per_test,
        ae_shared_s12=ae_shared_s12,
        ae_indep_s12=ae_indep_s12,
        ae_shared_total=ae_shared_tot,
        ae_indep_total=ae_indep_tot,
        window_k=window_k,
    )

    json_report: Dict[str, Any] = {
        "name": name,
        "split_protocol": split_protocol,
        "window_k": int(window_k),
        "noise_dim": int(noise_dim),
        "alpha_noise": alpha,
        "k_neighbors": int(k_neighbors),
        "n_seeds": n_seeds,
        "seeds": seeds_list,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "shared_seconds_stats": {
            "frac_contains_train_timestep": shared_stats["frac_contains_train_timestep"],
            "frac_shared_raw_seconds_pos": shared_stats["frac_shared_raw_seconds_pos"],
            "min_shared_seconds": shared_stats["min_shared_seconds"],
            "max_shared_seconds": shared_stats["max_shared_seconds"],
            "mean_shared_seconds": shared_stats["mean_shared_seconds"],
            "median_shared_seconds": shared_stats["median_shared_seconds"],
            "min_cross_split_gap": shared_stats["min_cross_split_gap"],
        },
        "references": {
            "video_only": video_only_report,
            "real_wifi": real_wifi_report,
        },
        "results": {
            "s12": summary_s12,
            "total": summary_tot,
        },
        "buckets": buckets,
    }

    arrays: Dict[str, np.ndarray] = {
        "preds_shared_seeds": preds_shared_seeds,
        "preds_indep_seeds": preds_indep_seeds,
        "preds_video_only": preds_vid,
        "targets_5": y_te,
        "gt_total_raw": gt_tot_te,
        "indices": te,
        "shared_raw_seconds": m_per_test,
        "contains_train_timestep": contains_train,
    }
    if preds_wifi is not None:
        arrays["preds_real_wifi"] = preds_wifi
    return json_report, arrays


def compute_verdict(experiments: Dict[str, Dict[str, Any]], alpha_sig: float = 0.05) -> Dict[str, Any]:
    """Compute automatic Green/Yellow/Red gate verdict across the 3 experiments."""

    def _is_sig_positive(exp_name: str, target: str, test_key: str) -> bool:
        res = experiments[exp_name]["results"][target]
        return bool(res["median_gain"] > 0.0 and res[test_key]["pvalue"] < alpha_sig)

    a_k60_pos_s12 = _is_sig_positive("proto_a_k60", "s12", "wilcoxon_greater")
    a_k60_pos_tot = _is_sig_positive("proto_a_k60", "total", "wilcoxon_greater")

    b_k60_leak_s12 = _is_sig_positive("proto_b_k60", "s12", "wilcoxon_two_sided")
    b_k60_leak_tot = _is_sig_positive("proto_b_k60", "total", "wilcoxon_two_sided")
    a_k1_leak_s12 = _is_sig_positive("proto_a_k1", "s12", "wilcoxon_two_sided")
    a_k1_leak_tot = _is_sig_positive("proto_a_k1", "total", "wilcoxon_two_sided")

    null_failed = b_k60_leak_s12 or b_k60_leak_tot or a_k1_leak_s12 or a_k1_leak_tot
    if null_failed:
        level = "RED"
        reason = "One or more null controls (proto_b_k60 or proto_a_k1) showed statistically significant positive placebo gain."
    elif a_k60_pos_s12 and a_k60_pos_tot:
        level = "GREEN"
        reason = (
            "proto_a_k60 shows significant positive placebo gain on both S1+S2 and Total, "
            "while both null controls (proto_b_k60, proto_a_k1) show no significant positive gain."
        )
    else:
        level = "YELLOW"
        reason = (
            "Null controls passed, but proto_a_k60 did not reach significance (p < 0.05) on both S1+S2 and Total."
        )

    return {
        "level": level,
        "alpha": float(alpha_sig),
        "reason": reason,
        "checks": {
            "proto_a_k60_sig_pos_s12": a_k60_pos_s12,
            "proto_a_k60_sig_pos_total": a_k60_pos_tot,
            "proto_b_k60_null_ok_s12": not b_k60_leak_s12,
            "proto_b_k60_null_ok_total": not b_k60_leak_tot,
            "proto_a_k1_null_ok_s12": not a_k1_leak_s12,
            "proto_a_k1_null_ok_total": not a_k1_leak_tot,
        },
        "rule": (
            "RED if either null control (proto_b_k60 or proto_a_k1) has median_gain > 0 and "
            "two-sided Wilcoxon p < alpha on s12 or total; "
            "GREEN if no null failure and proto_a_k60 has median_gain > 0 and one-sided "
            "Wilcoxon(greater) p < alpha on both s12 and total; otherwise YELLOW."
        ),
    }


def run_m14_suite(
    gt_path: Union[str, Path],
    split_mat_path: Union[str, Path],
    vis_features_path: Union[str, Path],
    output_dir: Union[str, Path],
    real_wifi_path: Optional[Union[str, Path]] = None,
    noise_dim: int = DEFAULT_NOISE_DIM,
    alpha_noise: float = DEFAULT_ALPHA_NOISE,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
    n_seeds: int = DEFAULT_N_SEEDS,
    seed_offset: int = DEFAULT_SEED_OFFSET,
    camera_ids: Sequence[int] = DEFAULT_CAMERA_IDS,
    total_timesteps: Optional[int] = TOTAL_TIMESTEPS,
    protocol_b_splits: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full 3-experiment M14 noise placebo suite and save JSON/NPZ artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_counts_6 = load_gt_counts(gt_path, total_timesteps=total_timesteps)
    vis_features_6, vis_feature_mode = load_visual_features_with_mode(
        vis_features_path,
        camera_ids=camera_ids,
        total_timesteps=total_timesteps,
        split_mat_path=split_mat_path,
    )
    real_wifi_28 = (
        load_real_wifi_features(real_wifi_path, total_timesteps=total_timesteps)
        if real_wifi_path is not None
        else None
    )

    proto_a_tr, proto_a_te = load_protocol_a_split(split_mat_path)
    proto_a_va = np.empty(0, dtype=np.int64)
    if protocol_b_splits is None:
        proto_b_tr, proto_b_va, proto_b_te = get_protocol_b_splits()
    else:
        proto_b_tr, proto_b_va, proto_b_te = protocol_b_splits

    seeds = [int(seed_offset) + i for i in range(int(n_seeds))]

    split_lookup = {
        "legacy_swap": (proto_a_tr, proto_a_va, proto_a_te),
        "contiguous_guard": (proto_b_tr, proto_b_va, proto_b_te),
    }

    experiments: Dict[str, Dict[str, Any]] = {}
    saved_npz_paths: Dict[str, str] = {}

    for spec in EXPERIMENT_SPECS:
        exp_name = spec["name"]
        split_protocol = spec["split_protocol"]
        window_k = spec["window_k"]
        tr_idx, va_idx, te_idx = split_lookup[split_protocol]

        report, arrays = run_single_experiment(
            name=exp_name,
            split_protocol=split_protocol,
            window_k=window_k,
            train_idx=tr_idx,
            val_idx=va_idx,
            test_idx=te_idx,
            gt_counts_6=gt_counts_6,
            vis_features_6=vis_features_6,
            real_wifi_28=real_wifi_28,
            noise_dim=noise_dim,
            alpha_noise=alpha_noise,
            k_neighbors=k_neighbors,
            seeds=seeds,
        )
        exp_npz = save_experiment_npz(
            out_dir / f"m14_{exp_name}_preds.npz",
            seen_cameras=camera_ids,
            unseen_indices=DEFAULT_UNSEEN_INDICES,
            **arrays,
        )
        saved_npz_paths[exp_name] = exp_npz
        report["preds_npz"] = exp_npz
        experiments[exp_name] = report

        if exp_name == "proto_a_k60":
            main_npz = save_experiment_npz(
                out_dir / "m14_preds.npz",
                seen_cameras=camera_ids,
                unseen_indices=DEFAULT_UNSEEN_INDICES,
                **arrays,
            )
            saved_npz_paths["m14_preds"] = main_npz

    verdict = compute_verdict(experiments)
    json_path = out_dir / "m14_results.json"

    result: Dict[str, Any] = {
        "experiment": "m14_noise_placebo",
        "evaluation_type": "real_gt",
        "split_protocol": "multi_protocol:legacy_swap+contiguous_guard",
        "git_commit": get_git_commit(cwd=repo_root),
        "seed": int(seed_offset),
        "seeds": seeds,
        "n_seeds": int(n_seeds),
        "config": {
            "noise_dim": int(noise_dim),
            "alpha_noise": float(alpha_noise),
            "k_neighbors": int(k_neighbors),
            "camera_ids": [int(c) for c in camera_ids],
            "total_timesteps": int(gt_counts_6.shape[0]),
            "block_size": BLOCK_SIZE,
            "num_blocks": NUM_BLOCKS,
            "std_floor": STD_FLOOR,
            "protocol_b_blocks": {
                "train": list(PROTOCOL_B_TRAIN_BLOCKS),
                "val": list(PROTOCOL_B_VAL_BLOCKS),
                "test": list(PROTOCOL_B_TEST_BLOCKS),
                "guard": list(PROTOCOL_B_GUARD_BLOCKS),
            },
            "vis_feature_mode": vis_feature_mode,
            "visual_diff_note": (
                "First-order causal backward difference df_c(t) = f_c(t) - f_c(t-1), "
                "df_c(0) = 0.0; standardized strictly using train_idx mean/std."
            ),
            "has_real_wifi": real_wifi_28 is not None,
        },
        "experiments": experiments,
        "verdict": verdict,
        "artifacts": {
            "results_json": str(json_path),
            "preds_npz": saved_npz_paths["m14_preds"],
            "per_experiment_npz": {
                k: v for k, v in saved_npz_paths.items() if k != "m14_preds"
            },
        },
    }

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
