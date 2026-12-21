"""Deterministic 2D asymmetric sensor-degradation evaluation grid for Route 1.

Pure PyTorch / NumPy / SciPy / h5py implementation (NO ``cv2``, NO ``sklearn``).
Feeds pixel-identical deterministic corrupted tensors to every evaluated model:
    - ``B0_wifi`` (frozen DetectionLeNet)
    - ``B0_vis`` (frozen per-camera DetectionResNet34, blind zones zeroed)
    - ``SimpleAvg`` (0.5 * y_vis + 0.5 * y_wifi on visible zones, y_wifi on blind zones)
    - ``B1_hdanet`` (vanilla FusionNet checkpoint)
    - ``B2_matched_nowifi`` (vanilla FusionNetMatchedNoWiFi checkpoint)
    - ``DetGate`` (DetGateFusionNet checkpoint)
    - ``HeteroBayes`` (HeteroBayesFusionNet checkpoint)
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as scio
import scipy.stats
import torch
import yaml
from torch import nn

# Ensure project root importability when executed directly as a script
try:
    import rootutils

    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
except Exception:
    import sys

    _ROOT = str(Path(__file__).resolve().parents[1])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

from scripts.eval_offline import compute_crowd_metrics
from src.data.fusion_datamodule import (
    PROTOCOL_B_GUARD_BLOCKS,
    blocks_to_indices,
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
    reconstruct_full_video,
)
from src.data.sensor_corruptions import (
    CUTOUT_SWEEP_FRACS,
    DEFAULT_VIDEO_NORM_MODE,
    LOWLIGHT_SWEEP_GAMMAS,
    MOTION_BLUR_SWEEP_KERNELS,
    apply_cutout_fixed,
    apply_test_visual_regime,
    apply_unseen_blackout,
    apply_unseen_lowlight,
    apply_unseen_motion_blur,
    resolve_freeze_source_indices,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.pretrained_utils import (
    _resolve_video_ckpt_path,
    load_video_backbones,
    load_wifi_backbone,
)

DEFAULT_VISUAL_REGIMES: Tuple[str, ...] = (
    "clean",
    "seen_cutout_50",
    "unseen_lowlight_g4",
    "unseen_motion_blur_k17",
    "unseen_blackout",
    "unseen_freeze_lag30",
)

DEFAULT_GRID_VISUAL_REGIMES: Tuple[str, ...] = (
    "clean",
    "seen_cutout_50",
    "unseen_lowlight_g4",
    "unseen_blackout",
)

DEFAULT_GRID_WIFI_REGIMES: Tuple[str, ...] = (
    "wifi_clean_14ap",
    "unseen_r1_rap6",
    "unseen_r1_rap10",
)

DEFAULT_ALL_WIFI_REGIMES: Tuple[str, ...] = (
    "wifi_clean_14ap",
    "unseen_r1_rap4",
    "unseen_r1_rap6",
    "unseen_r1_rap10",
)

R1_WIFI_FILENAMES: Dict[str, str] = {
    "unseen_r1_rap4": "des_maps_wifi_fz15_sigma2_bs1_sw60_rap4.mat",
    "unseen_r1_rap6": "des_maps_wifi_fz15_sigma2_bs1_sw60_rap6.mat",
    "unseen_r1_rap10": "des_maps_wifi_fz15_sigma2_bs1_sw60_rap10.mat",
}


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _deterministic_seed(base_seed: int, *parts: str) -> int:
    """Stable SHA256-derived seed (never uses Python's salted hash)."""
    digest = hashlib.sha256("::".join([str(base_seed), *parts]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_indices_sha256(indices: Sequence[int]) -> str:
    """Compute deterministic SHA-256 hex digest of ordered evaluated timestamp indices."""
    payload = ",".join(str(int(i)) for i in indices).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_min_guard_gap_sec(
    eval_indices: Sequence[int],
    reference_indices: Sequence[int],
) -> Optional[int]:
    """Compute minimum ``|t_eval - t_ref|`` separation in seconds between index sets."""
    a = np.asarray(eval_indices, dtype=np.int64)
    b = np.asarray(reference_indices, dtype=np.int64)
    if a.size == 0 or b.size == 0:
        return None
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    pos = np.searchsorted(b_sorted, a_sorted)
    diffs: List[np.ndarray] = []
    valid_right = pos < len(b_sorted)
    if np.any(valid_right):
        diffs.append(np.abs(a_sorted[valid_right] - b_sorted[pos[valid_right]]))
    valid_left = pos > 0
    if np.any(valid_left):
        diffs.append(np.abs(a_sorted[valid_left] - b_sorted[pos[valid_left] - 1]))
    if not diffs:
        return None
    return int(min(int(d.min()) for d in diffs))


def get_git_provenance_info(project_root: Path) -> Tuple[str, Optional[bool], bool]:
    """Return ``(git_head_sha, is_dirty_or_none, git_verified)`` safely.

    Outside a git worktree (e.g., ``git archive``), returns ``("unknown", None, False)``
    so callers never misreport ``code_git_dirty=False`` as verified clean.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return head, bool(status), True
    except Exception:
        return "unknown", None, False


def get_git_provenance(project_root: Path) -> Tuple[str, Optional[bool]]:
    """Return ``(git_head_sha, is_dirty_or_none)`` cleanly without raising if git is unavailable."""
    head, dirty, _ = get_git_provenance_info(project_root)
    return head, dirty


def verify_gt_identity(
    targets_5z: np.ndarray,
    gt_total_raw: np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Strictly verify ``abs(targets_5z.sum(1) - gt_total_raw).max() <= tol``."""
    t = np.asarray(targets_5z, dtype=np.float64)
    g = np.asarray(gt_total_raw, dtype=np.float64).reshape(-1)
    if t.ndim != 2 or t.shape[0] != g.shape[0]:
        raise AssertionError(
            f"GT identity shape mismatch: targets_5z={t.shape}, gt_total_raw={g.shape}"
        )
    if t.shape[0] == 0:
        return True
    max_err = float(np.max(np.abs(t.sum(axis=1) - g)))
    if not np.isfinite(max_err) or max_err > float(tol):
        raise AssertionError(
            f"GT identity violated: max |sum(gt_5z) - gt_total| = {max_err} > {tol}"
        )
    return True


def parse_ap_count_from_wifi_regime(regime_name: str, total_aps: int = 14) -> int:
    """Map canonical WiFi regime names to active AP count (14, 10, 8, 4)."""
    name = str(regime_name).lower()
    if "clean" in name and "14ap" in name:
        return int(total_aps)
    m_rem = re.search(r"rap(\d+)", name)
    if m_rem:
        return max(0, int(total_aps) - int(m_rem.group(1)))
    m_abs = re.search(r"(\d+)ap", name)
    if m_abs:
        return int(m_abs.group(1))
    return int(total_aps)


def resolve_ckpt_path(ckpt_path: str, project_root: Path) -> Path:
    """Resolve a checkpoint path relative to cwd first, then ``project_root``."""
    p = Path(ckpt_path)
    if p.is_absolute() or p.exists():
        return p.resolve()
    cand = project_root / p
    if cand.exists():
        return cand.resolve()
    return p.resolve()


def resolve_single_cam_v3_slot(
    video_list: Sequence[int],
    fusion_video_scheme: int,
    target_cam: int = 3,
) -> int:
    """Locate 0-based slot of ``target_cam`` (default V3) within active ordered cameras."""
    active_cams = [int(c) for c in list(video_list)[: int(fusion_video_scheme)]]
    if int(target_cam) not in active_cams:
        raise ValueError(
            f"Target camera V{int(target_cam)} not found in active ordered cameras {active_cams} "
            f"(fusion_video_scheme={int(fusion_video_scheme)}, video_list={list(video_list)})."
        )
    return active_cams.index(int(target_cam))


def validate_checkpoint_eval_contract(
    *,
    model_name: str,
    model: nn.Module,
    eval_video_list: Sequence[int],
    eval_fusion_video_scheme: int,
    eval_split_protocol: str,
    ckpt_dm_hparams: Optional[Dict[str, Any]] = None,
    cfg_split_protocol: Optional[str] = None,
) -> None:
    """Fail fast if checkpoint camera order, count, or split protocol mismatches evaluator args."""
    net = getattr(model, "net", model)
    eval_scheme = int(eval_fusion_video_scheme)
    eval_active = [int(c) for c in list(eval_video_list)[:eval_scheme]]

    if hasattr(net, "fusion_video_scheme"):
        model_scheme = int(net.fusion_video_scheme)
        if model_scheme != eval_scheme:
            raise ValueError(
                f"Contract mismatch for {model_name}: checkpoint fusion_video_scheme "
                f"({model_scheme}) != evaluator --fusion-video-scheme ({eval_scheme})."
            )
    if hasattr(net, "video_list"):
        model_video_list = [int(c) for c in list(net.video_list)]
        model_active = model_video_list[:eval_scheme]
        if model_active != eval_active:
            raise ValueError(
                f"Contract mismatch for {model_name}: checkpoint active cameras "
                f"{model_active} != evaluator ordered active cameras {eval_active}."
            )

    # Check pretrained expected_split_protocol guards embedded on net
    for attr in ("_wifi_expected_split_protocol", "_video_expected_split_protocol"):
        exp_proto = getattr(net, attr, None)
        if exp_proto and str(exp_proto) != str(eval_split_protocol):
            raise ValueError(
                f"Split protocol mismatch for {model_name}: {attr}={exp_proto!r} "
                f"!= evaluator --split-protocol {eval_split_protocol!r}."
            )

    # Check datamodule_hyper_parameters stored inside the checkpoint when present
    if isinstance(ckpt_dm_hparams, dict) and ckpt_dm_hparams:
        if "split_protocol" in ckpt_dm_hparams and ckpt_dm_hparams["split_protocol"] is not None:
            ckpt_proto = str(ckpt_dm_hparams["split_protocol"])
            if ckpt_proto != str(eval_split_protocol):
                raise ValueError(
                    f"Split protocol mismatch for {model_name}: checkpoint "
                    f"datamodule_hyper_parameters.split_protocol={ckpt_proto!r} "
                    f"!= evaluator --split-protocol {eval_split_protocol!r}."
                )
        if "fusion_video_scheme" in ckpt_dm_hparams and ckpt_dm_hparams["fusion_video_scheme"] is not None:
            ckpt_scheme = int(ckpt_dm_hparams["fusion_video_scheme"])
            if ckpt_scheme != eval_scheme:
                raise ValueError(
                    f"Contract mismatch for {model_name}: checkpoint "
                    f"datamodule_hyper_parameters.fusion_video_scheme={ckpt_scheme} "
                    f"!= evaluator --fusion-video-scheme {eval_scheme}."
                )
            if "video_list" in ckpt_dm_hparams and ckpt_dm_hparams["video_list"] is not None:
                ckpt_active = [int(c) for c in list(ckpt_dm_hparams["video_list"])[:ckpt_scheme]]
                if ckpt_active != eval_active:
                    raise ValueError(
                        f"Contract mismatch for {model_name}: checkpoint "
                        f"datamodule_hyper_parameters active cameras {ckpt_active} "
                        f"!= evaluator ordered active cameras {eval_active}."
                    )
    elif cfg_split_protocol is not None and str(cfg_split_protocol) != str(eval_split_protocol):
        raise ValueError(
            f"Split protocol mismatch for {model_name}: composed Hydra cfg.data.split_protocol="
            f"{cfg_split_protocol!r} != evaluator --split-protocol {eval_split_protocol!r} "
            "(checkpoint lacks datamodule_hyper_parameters)."
        )


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Exact Mann-Whitney U / rank-sum AUROC using pure NumPy + SciPy (no sklearn)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.ndim != 1 or y.ndim != 1 or len(s) != len(y):
        raise ValueError(f"Expected matching 1D arrays, got {s.shape} and {y.shape}")
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = scipy.stats.rankdata(s, method="average")
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_spearman_rho(values: np.ndarray, severities: np.ndarray) -> Optional[float]:
    """Pure SciPy Spearman rank correlation (returns None if constant/degenerate)."""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(severities, dtype=np.float64)
    if len(v) < 2 or np.all(v == v[0]) or np.all(s == s[0]):
        return None
    res = scipy.stats.spearmanr(v, s)
    rho = float(res.statistic if hasattr(res, "statistic") else res[0])
    if not np.isfinite(rho):
        return None
    return rho


def compute_predictive_calibration_metrics(
    mu: np.ndarray,
    sigma: np.ndarray,
    target: np.ndarray,
    *,
    num_bins: int = 5,
) -> Dict[str, Any]:
    """Compute true predictive calibration metrics (pure NumPy, zero sklearn).

    Includes 5-quantile reliability bins (safe under constant/tied ``sigma`` via stable
    rank splitting), empirical coverage ``cov_50/68/90``, ``mean_width_90``, and mean
    held-out Gaussian NLL.
    """
    mu_f = np.asarray(mu, dtype=np.float64).reshape(-1)
    sig_f = np.maximum(np.asarray(sigma, dtype=np.float64).reshape(-1), 1e-12)
    y_f = np.asarray(target, dtype=np.float64).reshape(-1)
    if not (mu_f.shape == sig_f.shape == y_f.shape):
        raise ValueError(
            f"Expected matching arrays for calibration, got {mu_f.shape}, {sig_f.shape}, {y_f.shape}"
        )
    if mu_f.size == 0:
        return {
            "num_samples": 0,
            "mean_pred_sigma": None,
            "empirical_rms": None,
            "mean_abs_err": None,
            "cov_50": None,
            "cov_68": None,
            "cov_90": None,
            "mean_width_90": None,
            "gaussian_nll": None,
            "reliability_bins": [],
        }

    residual = y_f - mu_f
    abs_err = np.abs(residual)
    sq_err = residual * residual
    var_f = sig_f * sig_f

    z_50 = 0.67448975
    z_68 = 1.0
    z_90 = 1.64485363

    cov_50 = float(np.mean(abs_err <= z_50 * sig_f))
    cov_68 = float(np.mean(abs_err <= z_68 * sig_f))
    cov_90 = float(np.mean(abs_err <= z_90 * sig_f))
    mean_width_90 = float(2.0 * z_90 * np.mean(sig_f))
    gaussian_nll = float(np.mean(0.5 * (sq_err / var_f + np.log(2.0 * np.pi * var_f))))

    # Rank-based quantile binning handles constant/tied sigma without crashing.
    order = np.argsort(sig_f, kind="mergesort")
    n_bins = max(1, min(int(num_bins), int(order.size)))
    chunks = np.array_split(order, n_bins)
    reliability_bins: List[Dict[str, Any]] = []
    for b_idx, idx in enumerate(chunks):
        if idx.size == 0:
            continue
        reliability_bins.append(
            {
                "bin_idx": int(b_idx),
                "count": int(idx.size),
                "sigma_min": float(np.min(sig_f[idx])),
                "sigma_max": float(np.max(sig_f[idx])),
                "mean_pred_sigma": float(np.mean(sig_f[idx])),
                "empirical_rms": float(np.sqrt(np.mean(sq_err[idx]))),
                "mean_abs_err": float(np.mean(abs_err[idx])),
            }
        )

    return {
        "num_samples": int(mu_f.size),
        "mean_pred_sigma": float(np.mean(sig_f)),
        "empirical_rms": float(np.sqrt(np.mean(sq_err))),
        "mean_abs_err": float(np.mean(abs_err)),
        "cov_50": cov_50,
        "cov_68": cov_68,
        "cov_90": cov_90,
        "mean_width_90": mean_width_90,
        "gaussian_nll": gaussian_nll,
        "reliability_bins": reliability_bins,
    }


def _summarize_cell_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    video_list: Sequence[int],
    fusion_video_scheme: int,
    *,
    vis_weights: Optional[np.ndarray] = None,
    log_var_v: Optional[np.ndarray] = None,
    log_var_w: Optional[np.ndarray] = None,
    alpha_t: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute canonical crowd metrics + blind-zone D + uncertainty/weight summaries."""
    base = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=video_list,
        fusion_video_scheme=fusion_video_scheme,
    )
    m = base["metrics"]
    unseen_indices = [int(z[1:]) - 1 for z in base["unseen_zones"]]
    blind_sum_mae = float(sum(m[f"s{i + 1}_mae"] for i in unseen_indices))

    summary: Dict[str, Any] = {
        "num_samples": base["num_samples"],
        "sum_zone_mae": float(m["sum_zone_mae"]),
        "S": float(m["sum_zone_mae"]),
        "total_mae": float(m["total_mae"]),
        "T": float(m["total_mae"]),
        "total_mse": float(m["total_mse"]),
        "total_mape": float(m["total_mape"]),
        "total_acc": float(m["total_acc"]),
        "seen_mae": float(m["seen_mae"]),
        "unseen_mae": float(m["unseen_mae"]),
        "U": float(m["unseen_mae"]),
        "blind_sum_mae": blind_sum_mae,
        "D": blind_sum_mae,
        "cancel_ratio": float(m["cancel_ratio"]),
        "cancel_pct": float(100.0 * m["cancel_ratio"]),
        "s1_mae": float(m["s1_mae"]),
        "s2_mae": float(m["s2_mae"]),
        "s3_mae": float(m["s3_mae"]),
        "s4_mae": float(m["s4_mae"]),
        "s5_mae": float(m["s5_mae"]),
        "mean_vis_weight": float(np.mean(vis_weights)) if vis_weights is not None and vis_weights.size > 0 else None,
        "mean_vis_weight_per_cam": (
            [float(x) for x in np.mean(vis_weights, axis=0)]
            if vis_weights is not None and vis_weights.size > 0
            else None
        ),
        "mean_sigma_v": (
            float(np.mean(np.exp(0.5 * np.clip(log_var_v, -20.0, 20.0))))
            if log_var_v is not None and log_var_v.size > 0
            else None
        ),
        "mean_sigma_v_per_cam": (
            [float(x) for x in np.mean(np.exp(0.5 * np.clip(log_var_v, -20.0, 20.0)), axis=0)]
            if log_var_v is not None and log_var_v.size > 0
            else None
        ),
        "mean_sigma_w": (
            float(np.mean(np.exp(0.5 * np.clip(log_var_w, -20.0, 20.0))))
            if log_var_w is not None and log_var_w.size > 0
            else None
        ),
        "mean_alpha_t": (
            float(np.mean(alpha_t)) if alpha_t is not None and alpha_t.size > 0 else None
        ),
    }
    return summary


@dataclass
class ModelRunner:
    """Unified batched inference wrapper returning predictions and optional uncertainty stats."""

    name: str
    predict_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, Optional[np.ndarray]]]
    has_sigma_v: bool = False


def make_fusion_runner(
    name: str,
    model: nn.Module,
    *,
    device: torch.device,
    batch_size: int = 128,
) -> ModelRunner:
    """Wrap any LightningModule or nn.Module (FusionNet, B2, DetGate, HeteroBayes)."""
    net = getattr(model, "net", model)
    has_forward_dict = hasattr(net, "forward_dict")
    model = model.to(device)
    model.eval()

    @torch.no_grad()
    def _run(wifi_cpu: torch.Tensor, video_cpu: torch.Tensor) -> Dict[str, Optional[np.ndarray]]:
        n = int(wifi_cpu.shape[0])
        preds_list: List[np.ndarray] = []
        vw_list: List[np.ndarray] = []
        lvv_list: List[np.ndarray] = []
        lvw_list: List[np.ndarray] = []
        lvw_eff_list: List[np.ndarray] = []
        mu_v_list: List[np.ndarray] = []
        mu_w_list: List[np.ndarray] = []
        mu_w_cal_list: List[np.ndarray] = []
        alpha_list: List[np.ndarray] = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            w_b = wifi_cpu[start:end].to(device)
            v_b = video_cpu[start:end].to(device)
            if has_forward_dict:
                out = net.forward_dict((w_b, v_b))
                preds_list.append(out["preds"].detach().cpu().numpy())
                if out.get("vis_weights") is not None:
                    vw_list.append(out["vis_weights"].detach().cpu().numpy())
                if out.get("log_var_v") is not None:
                    lvv_list.append(out["log_var_v"].detach().cpu().numpy())
                if out.get("log_var_w") is not None:
                    lvw_list.append(out["log_var_w"].detach().cpu().numpy())
                if out.get("log_var_w_eff") is not None:
                    lvw_eff_list.append(out["log_var_w_eff"].detach().cpu().numpy())
                if out.get("mu_v") is not None:
                    mu_v_list.append(out["mu_v"].detach().cpu().numpy())
                if out.get("mu_w") is not None:
                    mu_w_list.append(out["mu_w"].detach().cpu().numpy())
                if out.get("mu_w_cal") is not None:
                    mu_w_cal_list.append(out["mu_w_cal"].detach().cpu().numpy())
                if out.get("alpha_t") is not None:
                    alpha_list.append(out["alpha_t"].detach().cpu().numpy())
            else:
                out_t = model((w_b, v_b))
                preds_list.append(out_t.detach().cpu().numpy())

        return {
            "preds": np.concatenate(preds_list, axis=0),
            "vis_weights": np.concatenate(vw_list, axis=0) if vw_list else None,
            "log_var_v": np.concatenate(lvv_list, axis=0) if lvv_list else None,
            "log_var_w": np.concatenate(lvw_list, axis=0) if lvw_list else None,
            "log_var_w_eff": np.concatenate(lvw_eff_list, axis=0) if lvw_eff_list else None,
            "mu_v": np.concatenate(mu_v_list, axis=0) if mu_v_list else None,
            "mu_w": np.concatenate(mu_w_list, axis=0) if mu_w_list else None,
            "mu_w_cal": np.concatenate(mu_w_cal_list, axis=0) if mu_w_cal_list else None,
            "alpha_t": np.concatenate(alpha_list, axis=0) if alpha_list else None,
        }

    # Check if forward_dict emits log_var_v
    has_sigma_v = bool(has_forward_dict and hasattr(net, "log_var_min"))
    return ModelRunner(name=name, predict_fn=_run, has_sigma_v=has_sigma_v)


def make_unimodal_and_simple_avg_runners(
    lenet: nn.Module,
    resnet_models: nn.ModuleList,
    *,
    video_list: Sequence[int],
    fusion_video_scheme: int,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, ModelRunner]:
    """Build zero-training ``B0_wifi``, ``B0_vis``, and ``SimpleAvg`` runners."""
    lenet = lenet.to(device)
    lenet.eval()
    resnet_models = resnet_models.to(device)
    for r in resnet_models:
        r.eval()

    visible_cams = [int(c) for c in list(video_list)[:fusion_video_scheme]]
    visible_zones = [c - 1 for c in visible_cams if 1 <= c <= 5]

    @torch.no_grad()
    def _predict_unimodal(
        wifi_cpu: torch.Tensor, video_cpu: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = int(wifi_cpu.shape[0])
        wifi_preds: List[np.ndarray] = []
        vis_preds: List[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            w_b = wifi_cpu[start:end].to(device)
            v_b = video_cpu[start:end].to(device)
            wifi_preds.append(lenet(w_b).detach().cpu().numpy())
            cam_cols: List[np.ndarray] = []
            for k in range(fusion_video_scheme):
                frame = v_b[:, k * 3 : k * 3 + 3]
                cam_cols.append(resnet_models[k](frame).squeeze(1).detach().cpu().numpy())
            vis_preds.append(np.stack(cam_cols, axis=1) if cam_cols else np.empty((end - start, 0)))
        return np.concatenate(wifi_preds, axis=0), np.concatenate(vis_preds, axis=0)

    def _run_b0_wifi(wifi_cpu: torch.Tensor, video_cpu: torch.Tensor) -> Dict[str, Optional[np.ndarray]]:
        y_w, _ = _predict_unimodal(wifi_cpu, video_cpu)
        vw = np.zeros((len(y_w), fusion_video_scheme), dtype=np.float32)
        return {"preds": y_w, "vis_weights": vw, "log_var_v": None, "log_var_w": None, "alpha_t": None}

    def _run_b0_vis(wifi_cpu: torch.Tensor, video_cpu: torch.Tensor) -> Dict[str, Optional[np.ndarray]]:
        _, y_v = _predict_unimodal(wifi_cpu, video_cpu)
        preds = np.zeros((len(y_v), 5), dtype=np.float32)
        for k, z in enumerate(visible_zones):
            preds[:, z] = y_v[:, k]
        vw = np.ones((len(y_v), fusion_video_scheme), dtype=np.float32)
        return {"preds": preds, "vis_weights": vw, "log_var_v": None, "log_var_w": None, "alpha_t": None}

    def _run_simple_avg(
        wifi_cpu: torch.Tensor, video_cpu: torch.Tensor
    ) -> Dict[str, Optional[np.ndarray]]:
        y_w, y_v = _predict_unimodal(wifi_cpu, video_cpu)
        preds = y_w.copy()
        for k, z in enumerate(visible_zones):
            preds[:, z] = 0.5 * y_v[:, k] + 0.5 * y_w[:, z]
        vw = np.full((len(y_w), fusion_video_scheme), 0.5, dtype=np.float32)
        return {"preds": preds, "vis_weights": vw, "log_var_v": None, "log_var_w": None, "alpha_t": None}

    return {
        "B0_wifi": ModelRunner("B0_wifi", _run_b0_wifi, has_sigma_v=False),
        "B0_vis": ModelRunner("B0_vis", _run_b0_vis, has_sigma_v=False),
        "SimpleAvg": ModelRunner("SimpleAvg", _run_simple_avg, has_sigma_v=False),
    }


def _evaluate_calibration_sweeps(
    video_clean: torch.Tensor,
    wifi_clean: torch.Tensor,
    runners: Sequence[ModelRunner],
    *,
    scope_name: str,
    scope_slots: Sequence[int],
    scope_camera_ids: Sequence[int],
    norm_mode: str,
    eval_seed: int,
    cam_slot_for_cal: int = 0,
    targets_np: Optional[np.ndarray] = None,
    active_zone_indices: Optional[Sequence[int]] = None,
    timestamps_np: Optional[np.ndarray] = None,
    cal_npz_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute Spearman rho, AUROC, and true binned predictive calibration on visual sweeps."""
    sigma_runners = [r for r in runners if r.has_sigma_v]
    if not sigma_runners:
        return {}, {}

    sweep_specs: Dict[str, List[Tuple[float, Callable[[], torch.Tensor]]]] = {
        "unseen_lowlight": [
            (
                float(g),
                lambda g=g: apply_unseen_lowlight(
                    video_clean,
                    gamma=float(g),
                    camera_slots=scope_slots,
                    camera_ids=scope_camera_ids,
                    norm_mode=norm_mode,
                    seed=_deterministic_seed(eval_seed, "cal_lowlight", str(g)),
                ),
            )
            for g in LOWLIGHT_SWEEP_GAMMAS
        ],
        "unseen_motion_blur": [
            (
                float(k),
                lambda k=k: apply_unseen_motion_blur(
                    video_clean,
                    kernel_size=int(k),
                    direction="horizontal",
                    camera_slots=scope_slots,
                    norm_mode=norm_mode,
                ),
            )
            for k in MOTION_BLUR_SWEEP_KERNELS
        ],
        "cutout": [
            (
                float(f),
                lambda f=f: apply_cutout_fixed(
                    video_clean,
                    area_frac=float(f),
                    camera_slots=scope_slots,
                    fill_mode="zero",
                    mode="center",
                    norm_mode=norm_mode,
                    seed=_deterministic_seed(eval_seed, "cal_cutout", str(f)),
                ),
            )
            for f in CUTOUT_SWEEP_FRACS
        ],
    }

    # Pre-generate corrupted video tensors ONCE so every runner sees identical frames
    sweep_videos: Dict[str, List[Tuple[float, torch.Tensor]]] = {
        sweep_name: [(sev, fn()) for sev, fn in items]
        for sweep_name, items in sweep_specs.items()
    }
    blackout_video = apply_unseen_blackout(
        video_clean, mode="black", camera_slots=scope_slots, norm_mode=norm_mode
    )

    target_zone_idx: Optional[int] = None
    y_zone: Optional[np.ndarray] = None
    if (
        targets_np is not None
        and active_zone_indices is not None
        and 0 <= int(cam_slot_for_cal) < len(active_zone_indices)
    ):
        target_zone_idx = int(active_zone_indices[int(cam_slot_for_cal)])
        y_zone = np.asarray(targets_np[:, target_zone_idx], dtype=np.float64)

    ts_arr = (
        np.asarray(timestamps_np, dtype=np.int64)
        if timestamps_np is not None
        else np.arange(int(video_clean.shape[0]), dtype=np.int64)
    )

    results: Dict[str, Any] = {}
    summary_results: Dict[str, Any] = {}
    for runner in sigma_runners:
        model_cal: Dict[str, Any] = {}
        clean_out = runner.predict_fn(wifi_clean, video_clean)
        clean_lvv = clean_out["log_var_v"]
        if clean_lvv is None or clean_lvv.shape[1] <= cam_slot_for_cal:
            continue
        clean_sigma = np.exp(0.5 * np.clip(clean_lvv[:, cam_slot_for_cal], -20.0, 20.0))
        clean_mu_arr = clean_out.get("mu_v")
        clean_mu = (
            np.asarray(clean_mu_arr[:, cam_slot_for_cal], dtype=np.float64)
            if clean_mu_arr is not None
            else None
        )

        pooled_mu_parts: List[np.ndarray] = []
        pooled_sig_parts: List[np.ndarray] = []
        pooled_y_parts: List[np.ndarray] = []

        if clean_mu is not None and y_zone is not None:
            clean_cal = compute_predictive_calibration_metrics(clean_mu, clean_sigma, y_zone)
            pooled_mu_parts.append(clean_mu)
            pooled_sig_parts.append(clean_sigma)
            pooled_y_parts.append(y_zone)
        else:
            clean_cal = None

        for sweep_name, level_pairs in sweep_videos.items():
            all_sigmas: List[np.ndarray] = []
            all_sevs: List[np.ndarray] = []
            all_mus: List[np.ndarray] = []
            all_ys: List[np.ndarray] = []
            all_ts: List[np.ndarray] = []
            level_means: List[Dict[str, float]] = []
            degraded_sigmas: List[np.ndarray] = []

            for idx, (sev, v_deg) in enumerate(level_pairs):
                out = runner.predict_fn(wifi_clean, v_deg)
                lvv = out["log_var_v"]
                assert lvv is not None
                sig = np.exp(0.5 * np.clip(lvv[:, cam_slot_for_cal], -20.0, 20.0))
                all_sigmas.append(sig)
                all_sevs.append(np.full_like(sig, fill_value=float(sev), dtype=np.float64))
                all_ts.append(ts_arr)
                mu_arr = out.get("mu_v")
                if mu_arr is not None:
                    all_mus.append(np.asarray(mu_arr[:, cam_slot_for_cal], dtype=np.float64))
                if y_zone is not None:
                    all_ys.append(y_zone)
                level_means.append(
                    {"severity": float(sev), "mean_sigma_v": float(np.mean(sig))}
                )
                if idx > 0:
                    degraded_sigmas.append(sig)

            cat_sig = np.concatenate(all_sigmas, axis=0)
            cat_sev = np.concatenate(all_sevs, axis=0)
            cat_deg = np.concatenate(degraded_sigmas, axis=0)
            auroc_scores = np.concatenate([clean_sigma, cat_deg], axis=0)
            auroc_labels = np.concatenate(
                [np.zeros(len(clean_sigma), dtype=np.int64), np.ones(len(cat_deg), dtype=np.int64)],
                axis=0,
            )

            sweep_entry: Dict[str, Any] = {
                "spearman_rho": compute_spearman_rho(cat_sig, cat_sev),
                "auroc_degraded_vs_clean": compute_auroc(auroc_scores, auroc_labels),
                "levels": level_means,
            }
            if all_mus and all_ys:
                cat_mu = np.concatenate(all_mus, axis=0)
                cat_y = np.concatenate(all_ys, axis=0)
                cat_res = cat_y - cat_mu
                sweep_entry["predictive_calibration"] = compute_predictive_calibration_metrics(
                    cat_mu, cat_sig, cat_y
                )
                pooled_mu_parts.append(cat_mu)
                pooled_sig_parts.append(cat_sig)
                pooled_y_parts.append(cat_y)
                if cal_npz_arrays is not None:
                    prefix = f"{scope_name}__{runner.name}__{sweep_name}"
                    cal_npz_arrays[f"{prefix}__severity"] = cat_sev.astype(np.float64)
                    cal_npz_arrays[f"{prefix}__sigma_v"] = cat_sig.astype(np.float64)
                    cal_npz_arrays[f"{prefix}__residual_v"] = cat_res.astype(np.float64)
                    cal_npz_arrays[f"{prefix}__mu_v"] = cat_mu.astype(np.float64)
                    cal_npz_arrays[f"{prefix}__target_v"] = cat_y.astype(np.float64)
                    cal_npz_arrays[f"{prefix}__timestamps"] = np.concatenate(all_ts, axis=0)
            model_cal[sweep_name] = sweep_entry

        # Blackout vs clean AUROC
        blk_out = runner.predict_fn(wifi_clean, blackout_video)
        blk_lvv = blk_out["log_var_v"]
        assert blk_lvv is not None
        blk_sigma = np.exp(0.5 * np.clip(blk_lvv[:, cam_slot_for_cal], -20.0, 20.0))
        blk_entry: Dict[str, Any] = {
            "mean_sigma_v_clean": float(np.mean(clean_sigma)),
            "mean_sigma_v_blackout": float(np.mean(blk_sigma)),
            "auroc_degraded_vs_clean": compute_auroc(
                np.concatenate([clean_sigma, blk_sigma], axis=0),
                np.concatenate(
                    [np.zeros(len(clean_sigma), dtype=np.int64), np.ones(len(blk_sigma), dtype=np.int64)],
                    axis=0,
                ),
            ),
        }
        blk_mu_arr = blk_out.get("mu_v")
        if blk_mu_arr is not None and y_zone is not None:
            blk_mu = np.asarray(blk_mu_arr[:, cam_slot_for_cal], dtype=np.float64)
            blk_entry["predictive_calibration"] = compute_predictive_calibration_metrics(
                blk_mu, blk_sigma, y_zone
            )
            if clean_cal is not None:
                blk_entry["clean_predictive_calibration"] = clean_cal
            pooled_mu_parts.append(blk_mu)
            pooled_sig_parts.append(blk_sigma)
            pooled_y_parts.append(y_zone)
            if cal_npz_arrays is not None:
                prefix = f"{scope_name}__{runner.name}__unseen_blackout"
                cal_npz_arrays[f"{prefix}__severity"] = np.ones_like(blk_sigma, dtype=np.float64)
                cal_npz_arrays[f"{prefix}__sigma_v"] = blk_sigma.astype(np.float64)
                cal_npz_arrays[f"{prefix}__residual_v"] = (y_zone - blk_mu).astype(np.float64)
                cal_npz_arrays[f"{prefix}__mu_v"] = blk_mu.astype(np.float64)
                cal_npz_arrays[f"{prefix}__target_v"] = y_zone.astype(np.float64)
                cal_npz_arrays[f"{prefix}__timestamps"] = ts_arr
        model_cal["unseen_blackout"] = blk_entry
        results[runner.name] = model_cal

        if pooled_mu_parts:
            summary_results[runner.name] = {
                "target_zone_index": target_zone_idx,
                "clean": clean_cal,
                "all_sweeps_pooled": compute_predictive_calibration_metrics(
                    np.concatenate(pooled_mu_parts, axis=0),
                    np.concatenate(pooled_sig_parts, axis=0),
                    np.concatenate(pooled_y_parts, axis=0),
                ),
            }

    return results, summary_results


def _evaluate_wifi_calibration(
    *,
    wifi_by_regime: Dict[str, torch.Tensor],
    runners: Sequence[ModelRunner],
    raw_out_cache: Dict[Tuple[str, str, str, str], Dict[str, Optional[np.ndarray]]],
    targets_np: np.ndarray,
    timestamps_np: np.ndarray,
    cal_npz_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute true predictive calibration for WiFi head (raw & alpha-scaled, all 5 zones)."""
    wifi_cal: Dict[str, Any] = {}
    for runner in runners:
        if not runner.has_sigma_v:
            continue
        per_regime: Dict[str, Any] = {}
        pooled_mu_raw: List[np.ndarray] = []
        pooled_mu_cal: List[np.ndarray] = []
        pooled_sig_raw: List[np.ndarray] = []
        pooled_sig_scaled: List[np.ndarray] = []
        pooled_y: List[np.ndarray] = []
        pooled_ap: List[np.ndarray] = []
        pooled_alpha: List[np.ndarray] = []
        pooled_ts: List[np.ndarray] = []

        for w_name in wifi_by_regime:
            key = ("__clean__", "clean", w_name, runner.name)
            out = raw_out_cache.get(key)
            if out is None:
                continue
            lvw = out.get("log_var_w")
            mu_w = out.get("mu_w")
            if lvw is None or mu_w is None:
                continue
            mu_w_cal = out.get("mu_w_cal")
            if mu_w_cal is None:
                mu_w_cal = mu_w
            alpha_t = out.get("alpha_t")
            if alpha_t is None:
                alpha_t = np.ones((mu_w.shape[0], 1), dtype=np.float64)
            else:
                alpha_t = np.asarray(alpha_t, dtype=np.float64).reshape(-1, 1)

            sigma_w_raw = np.exp(0.5 * np.clip(np.asarray(lvw, dtype=np.float64), -20.0, 20.0))
            sigma_w_scaled = sigma_w_raw * alpha_t
            ap_count = parse_ap_count_from_wifi_regime(w_name)

            per_regime[w_name] = {
                "ap_count": int(ap_count),
                "mean_alpha_t": float(np.mean(alpha_t)),
                "raw": compute_predictive_calibration_metrics(mu_w, sigma_w_raw, targets_np),
                "scaled": compute_predictive_calibration_metrics(mu_w_cal, sigma_w_scaled, targets_np),
            }
            pooled_mu_raw.append(np.asarray(mu_w, dtype=np.float64))
            pooled_mu_cal.append(np.asarray(mu_w_cal, dtype=np.float64))
            pooled_sig_raw.append(sigma_w_raw)
            pooled_sig_scaled.append(sigma_w_scaled)
            pooled_y.append(targets_np)
            pooled_ap.append(np.full((mu_w.shape[0],), int(ap_count), dtype=np.int64))
            pooled_alpha.append(alpha_t.reshape(-1))
            pooled_ts.append(timestamps_np)

        if pooled_mu_raw:
            cat_mu_raw = np.concatenate(pooled_mu_raw, axis=0)
            cat_mu_cal = np.concatenate(pooled_mu_cal, axis=0)
            cat_sig_raw = np.concatenate(pooled_sig_raw, axis=0)
            cat_sig_scaled = np.concatenate(pooled_sig_scaled, axis=0)
            cat_y = np.concatenate(pooled_y, axis=0)
            cat_ap = np.concatenate(pooled_ap, axis=0)
            cat_alpha = np.concatenate(pooled_alpha, axis=0)
            cat_ts = np.concatenate(pooled_ts, axis=0)
            wifi_cal[runner.name] = {
                "per_regime": per_regime,
                "pooled": {
                    "raw": compute_predictive_calibration_metrics(cat_mu_raw, cat_sig_raw, cat_y),
                    "scaled": compute_predictive_calibration_metrics(cat_mu_cal, cat_sig_scaled, cat_y),
                },
            }
            if cal_npz_arrays is not None:
                prefix = f"wifi__{runner.name}"
                cal_npz_arrays[f"{prefix}__ap_count"] = cat_ap
                cal_npz_arrays[f"{prefix}__sigma_w_raw"] = cat_sig_raw
                cal_npz_arrays[f"{prefix}__sigma_w_scaled"] = cat_sig_scaled
                cal_npz_arrays[f"{prefix}__mu_w_raw"] = cat_mu_raw
                cal_npz_arrays[f"{prefix}__mu_w_cal"] = cat_mu_cal
                cal_npz_arrays[f"{prefix}__target_w"] = cat_y
                cal_npz_arrays[f"{prefix}__alpha_t"] = cat_alpha
                cal_npz_arrays[f"{prefix}__timestamps"] = cat_ts
    return wifi_cal


def run_degradation_grid_evaluation(
    *,
    wifi_by_regime: Dict[str, torch.Tensor],
    video_clean: torch.Tensor,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    runners: Sequence[ModelRunner],
    video_list: Sequence[int] = (3, 5, 4, 2, 1),
    fusion_video_scheme: int = 3,
    scopes: Optional[Dict[str, Sequence[int]]] = None,
    visual_regimes: Sequence[str] = DEFAULT_VISUAL_REGIMES,
    grid_visual_regimes: Sequence[str] = DEFAULT_GRID_VISUAL_REGIMES,
    grid_wifi_regimes: Sequence[str] = DEFAULT_GRID_WIFI_REGIMES,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    eval_seed: int = 12345,
    missing_wifi_regimes: Optional[Sequence[str]] = None,
    frame_indices: Optional[Sequence[int]] = None,
    full_video_clean: Optional[torch.Tensor] = None,
    allowed_history_indices: Optional[Sequence[int]] = None,
    save_calibration_npz: Optional[str | Path] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the full deterministic 2D degradation grid evaluation and return JSON-ready dict."""
    if "wifi_clean_14ap" not in wifi_by_regime:
        raise ValueError("wifi_by_regime must include 'wifi_clean_14ap'.")

    active_cams = [int(c) for c in list(video_list)[: int(fusion_video_scheme)]]
    active_zone_indices = [c - 1 for c in active_cams]
    if scopes is None:
        all_slots = list(range(fusion_video_scheme))
        v3_slot = resolve_single_cam_v3_slot(video_list, fusion_video_scheme, target_cam=3)
        scopes = {
            "single_cam_v3": [v3_slot],
            "all_cams": all_slots,
        }

    _, _, freeze_boundary_rule = resolve_freeze_source_indices(
        int(video_clean.shape[0]),
        lag=30,
        frame_indices=frame_indices,
        full_video_len=int(full_video_clean.shape[0]) if full_video_clean is not None else None,
        allowed_history_indices=allowed_history_indices,
    )

    targets_np = np.asarray(targets, dtype=np.float64)
    gt_total_np = np.asarray(gt_total_raw, dtype=np.float64)
    gt_identity_ok = verify_gt_identity(targets_np, gt_total_np)
    wifi_clean = wifi_by_regime["wifi_clean_14ap"]

    timestamps_list = (
        [int(i) for i in frame_indices]
        if frame_indices is not None
        else list(range(int(len(targets_np))))
    )
    timestamps_np = np.asarray(timestamps_list, dtype=np.int64)
    split_indices_sha256 = compute_indices_sha256(timestamps_list)
    project_root = Path(__file__).resolve().parents[1]
    git_head, git_dirty, git_verified = get_git_provenance_info(project_root)

    base_meta: Dict[str, Any] = {
        "eval_seed": int(eval_seed),
        "norm_mode": str(norm_mode),
        "fusion_video_scheme": int(fusion_video_scheme),
        "video_list": [int(c) for c in video_list],
        "active_cameras": active_cams,
        "active_zone_indices": active_zone_indices,
        "gt_identity_verified": bool(gt_identity_ok),
        "split_indices_sha256": split_indices_sha256,
        "min_guard_gap_sec": None,
        "checkpoint_sha256": {},
        "code_git_head": git_head,
        "code_git_dirty": git_dirty,
        "code_git_verified": bool(git_verified),
        "freeze_boundary_rule": str(freeze_boundary_rule),
        "num_samples": int(len(targets_np)),
        "models": [r.name for r in runners],
        "wifi_regimes_evaluated": list(wifi_by_regime.keys()),
        "wifi_regimes_missing": list(missing_wifi_regimes or []),
        "scopes": {k: [int(s) for s in v] for k, v in scopes.items()},
    }
    if meta:
        base_meta.update(meta)

    report: Dict[str, Any] = {
        "meta": base_meta,
        "visual_regimes": {},
        "wireless_regimes": {},
        "grid_2d": {},
        "calibration": {},
    }
    cal_npz_arrays: Optional[Dict[str, np.ndarray]] = (
        {"timestamps": timestamps_np} if save_calibration_npz is not None else None
    )

    # Cache exact runner cell results keyed by (scope_or_clean, visual_regime, wifi_regime, runner_name)
    # so shared cells across wireless_regimes / visual_regimes / grid_2d are evaluated exactly once.
    raw_out_cache: Dict[Tuple[str, str, str, str], Dict[str, Optional[np.ndarray]]] = {}
    summary_cache: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    def _eval_cell(
        scope_key: str,
        v_reg: str,
        w_reg: str,
        w_tensor: torch.Tensor,
        v_tensor: torch.Tensor,
        runner: ModelRunner,
    ) -> Dict[str, Any]:
        # Clean video is identical across scopes
        eff_scope = "__clean__" if v_reg == "clean" else scope_key
        key = (eff_scope, v_reg, w_reg, runner.name)
        if key not in summary_cache:
            out = runner.predict_fn(w_tensor, v_tensor)
            raw_out_cache[key] = out
            summary_cache[key] = _summarize_cell_metrics(
                preds=out["preds"],
                targets=targets_np,
                gt_total_raw=gt_total_np,
                video_list=video_list,
                fusion_video_scheme=fusion_video_scheme,
                vis_weights=out.get("vis_weights"),
                log_var_v=out.get("log_var_v"),
                log_var_w=out.get("log_var_w"),
                alpha_t=out.get("alpha_t"),
            )
        return summary_cache[key]

    # 1) Wireless-only regimes (clean video x available WiFi regimes)
    for w_name, w_tensor in wifi_by_regime.items():
        w_res: Dict[str, Any] = {}
        for runner in runners:
            w_res[runner.name] = _eval_cell("__clean__", "clean", w_name, w_tensor, video_clean, runner)
        report["wireless_regimes"][w_name] = w_res

    # 2) Visual regimes, 2D Asymmetric Grid, and Calibration per scope
    for scope_name, scope_slots in scopes.items():
        scope_camera_ids = [active_cams[int(s)] for s in scope_slots]
        # Pre-generate corrupted video tensors ONCE per (scope, visual_regime).
        # Seed depends on (eval_seed, v_reg) + per-camera ID (NOT scope_name),
        # so V3 receives bit-exact identical degradation across single_cam_v3 and all_cams.
        vis_needed = list(dict.fromkeys(list(visual_regimes) + list(grid_visual_regimes)))
        corrupted_videos: Dict[str, torch.Tensor] = {}
        for v_reg in vis_needed:
            if v_reg == "clean":
                corrupted_videos[v_reg] = video_clean
            else:
                reg_seed = _deterministic_seed(eval_seed, v_reg)
                corrupted_videos[v_reg] = apply_test_visual_regime(
                    video_clean,
                    v_reg,
                    camera_slots=scope_slots,
                    camera_ids=scope_camera_ids,
                    norm_mode=norm_mode,
                    seed=reg_seed,
                    frame_indices=frame_indices,
                    full_video=full_video_clean,
                    allowed_history_indices=allowed_history_indices,
                )

        # Visual-only regimes (against wifi_clean_14ap)
        scope_vis_res: Dict[str, Any] = {}
        for v_reg in visual_regimes:
            v_tensor = corrupted_videos[v_reg]
            cell_res: Dict[str, Any] = {}
            for runner in runners:
                cell_res[runner.name] = _eval_cell(
                    scope_name, v_reg, "wifi_clean_14ap", wifi_clean, v_tensor, runner
                )
            scope_vis_res[v_reg] = cell_res
        report["visual_regimes"][scope_name] = scope_vis_res

        # 2D Asymmetric Grid: visual x wireless
        scope_grid: Dict[str, Any] = {}
        for v_reg in grid_visual_regimes:
            v_tensor = corrupted_videos[v_reg]
            for w_reg in grid_wifi_regimes:
                if w_reg not in wifi_by_regime:
                    continue
                w_tensor = wifi_by_regime[w_reg]
                cell_key = f"{v_reg}__{w_reg}"
                cell_res = {}
                for runner in runners:
                    cell_res[runner.name] = _eval_cell(
                        scope_name, v_reg, w_reg, w_tensor, v_tensor, runner
                    )
                scope_grid[cell_key] = cell_res
        report["grid_2d"][scope_name] = scope_grid

        # Uncertainty calibration sweeps (dynamically locate V3 when present in scope)
        if 3 in scope_camera_ids:
            cam_slot_cal = int(scope_slots[scope_camera_ids.index(3)])
        else:
            cam_slot_cal = int(scope_slots[0]) if scope_slots else 0
        vis_cal, vis_summary = _evaluate_calibration_sweeps(
            video_clean=video_clean,
            wifi_clean=wifi_clean,
            runners=runners,
            scope_name=scope_name,
            scope_slots=scope_slots,
            scope_camera_ids=scope_camera_ids,
            norm_mode=norm_mode,
            eval_seed=eval_seed,
            cam_slot_for_cal=cam_slot_cal,
            targets_np=targets_np,
            active_zone_indices=active_zone_indices,
            timestamps_np=timestamps_np,
            cal_npz_arrays=cal_npz_arrays,
        )
        report["calibration"][scope_name] = vis_cal
        if vis_summary:
            report["calibration"].setdefault("__visual_summary__", {})[scope_name] = vis_summary

    wifi_cal = _evaluate_wifi_calibration(
        wifi_by_regime=wifi_by_regime,
        runners=runners,
        raw_out_cache=raw_out_cache,
        targets_np=targets_np,
        timestamps_np=timestamps_np,
        cal_npz_arrays=cal_npz_arrays,
    )
    if wifi_cal:
        report["calibration"]["__wifi__"] = wifi_cal

    if save_calibration_npz is not None and cal_npz_arrays is not None:
        npz_path = Path(save_calibration_npz)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(npz_path), **cal_npz_arrays)
        report["meta"]["calibration_npz_path"] = str(npz_path)

    return report


_R1_NET_INFERENCE_KEYS: Tuple[str, ...] = (
    "use_quality_cues",
    "use_vis_quality_cues",
    "use_wifi_quality_cues",
    "use_wifi_energy_deficit_cue",
    "use_alpha_calib",
    "gain_mode",
    "scale_wifi_var_by_alpha",
    "lambda_alpha",
    "alpha_min",
    "alpha_max",
    "equal_ridge_weight",
    "eps_alpha",
    "log_var_min",
    "log_var_max",
    "hidden_dim",
    "wifi_proj_dim",
    "video_norm_mode",
    "cue_eps",
)


def _is_concrete_yaml_value(val: Any) -> bool:
    """Return False for OmegaConf interpolation strings like ``${...}``."""
    if isinstance(val, str) and "${" in val:
        return False
    return True


def _find_sibling_hydra_config(ckpt_path: Path) -> Optional[Path]:
    """Locate sibling ``.hydra/config.yaml`` for a Lightning checkpoint in standard Hydra layout."""
    for base in (ckpt_path.parent.parent, ckpt_path.parent):
        cand = base / ".hydra" / "config.yaml"
        if cand.is_file():
            return cand
    return None


def _extract_recovered_net_config(
    ckpt: Any,
    ckpt_path: Path,
) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
    """Resolve effective Route 1 net config with 3-tier priority.

    Returns ``(net_config_dict_or_none, source_tag, source_path_or_none)``:
        1. ``checkpoint_r1_net_config``: embedded plain-Python dict saved on new checkpoints.
        2. ``sibling_hydra_config``: sibling ``.hydra/config.yaml`` next to legacy checkpoints.
        3. ``default_experiment_fallback``: neither present; caller relies on composed defaults.
    """
    if isinstance(ckpt, dict) and isinstance(ckpt.get("r1_net_config"), dict):
        raw_cfg = dict(ckpt["r1_net_config"])
        if "video_norm_mode" not in raw_cfg and "rgb_norm_mode" in raw_cfg:
            raw_cfg["video_norm_mode"] = raw_cfg["rgb_norm_mode"]
        return raw_cfg, "checkpoint_r1_net_config", str(ckpt_path)

    hydra_cfg_path = _find_sibling_hydra_config(ckpt_path)
    if hydra_cfg_path is not None:
        try:
            raw_yaml = yaml.safe_load(hydra_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            raw_yaml = None
        if isinstance(raw_yaml, dict):
            model_sec = raw_yaml.get("model")
            net_sec = model_sec.get("net") if isinstance(model_sec, dict) else None
            if isinstance(net_sec, dict):
                recovered: Dict[str, Any] = {}
                target_str = str(net_sec.get("_target_", ""))
                if target_str.endswith("HeteroBayesFusionNet"):
                    recovered["net_class"] = "HeteroBayesFusionNet"
                elif target_str.endswith("DetGateFusionNet"):
                    recovered["net_class"] = "DetGateFusionNet"
                for k in _R1_NET_INFERENCE_KEYS:
                    if k in net_sec and _is_concrete_yaml_value(net_sec[k]):
                        recovered[k] = net_sec[k]
                if "video_norm_mode" not in recovered and "rgb_norm_mode" in net_sec:
                    if _is_concrete_yaml_value(net_sec["rgb_norm_mode"]):
                        recovered["video_norm_mode"] = net_sec["rgb_norm_mode"]
                fc = net_sec.get("fusion_config")
                if isinstance(fc, dict):
                    for fk in ("fusion_video_scheme", "video_indices", "output_size"):
                        if fk in fc and _is_concrete_yaml_value(fc[fk]):
                            recovered[fk] = fc[fk]
                if recovered:
                    return recovered, "sibling_hydra_config", str(hydra_cfg_path)

    return None, "default_experiment_fallback", None


def _override_touches_net_key(overrides: Sequence[str], key: str) -> bool:
    """Return True if any explicit Hydra CLI override targets ``model.net.<key>``."""
    prefixes = (
        f"model.net.{key}=",
        f"+model.net.{key}=",
        f"++model.net.{key}=",
        f"~model.net.{key}",
    )
    return any(str(ov).startswith(prefixes) for ov in overrides)


def _snapshot_effective_net_config(net: nn.Module) -> Dict[str, Any]:
    """Snapshot effective inference-relevant attributes directly from an instantiated network."""
    snap: Dict[str, Any] = {
        "net_class": net.__class__.__name__,
    }
    if hasattr(net, "fusion_video_scheme"):
        snap["fusion_video_scheme"] = int(net.fusion_video_scheme)
    if hasattr(net, "video_list"):
        snap["video_list"] = [int(c) for c in list(net.video_list)]
    if hasattr(net, "output_size"):
        snap["output_size"] = int(net.output_size)
    for k in _R1_NET_INFERENCE_KEYS:
        if hasattr(net, k):
            val = getattr(net, k)
            if isinstance(val, bool):
                snap[k] = bool(val)
            elif isinstance(val, (int, float, str)):
                snap[k] = val
    return snap


def _load_lightning_ckpt_model_with_meta(
    experiment: str,
    ckpt_path: str,
    overrides: Sequence[str],
    project_root: Path,
    *,
    explicit_experiment: bool = False,
) -> Tuple[nn.Module, Optional[Dict[str, Any]], Optional[str], Dict[str, Any]]:
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import open_dict

    ckpt_p = Path(ckpt_path)
    ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    ckpt_dm_hparams = (
        dict(ckpt["datamodule_hyper_parameters"])
        if isinstance(ckpt, dict) and isinstance(ckpt.get("datamodule_hyper_parameters"), dict)
        else None
    )

    recovered_cfg, net_cfg_source, net_cfg_path = _extract_recovered_net_config(ckpt, ckpt_p)

    # Auto-align default experiment when bare path points to a different Route 1 architecture
    eff_experiment = experiment
    if not explicit_experiment and recovered_cfg is not None:
        r_cls = recovered_cfg.get("net_class")
        if r_cls == "HeteroBayesFusionNet" and experiment == "proto_b_r1_det_gate":
            eff_experiment = "proto_b_r1_hetero_bayes"
        elif r_cls == "DetGateFusionNet" and experiment == "proto_b_r1_hetero_bayes":
            eff_experiment = "proto_b_r1_det_gate"
    if (
        not explicit_experiment
        and net_cfg_source == "default_experiment_fallback"
        and eff_experiment == "proto_b_r1_hetero_bayes"
        and isinstance(state_dict, dict)
        and any("wifi_ref_log_energy" in k for k in state_dict.keys())
    ):
        eff_experiment = "proto_b_r1_hetero_v2"

    config_dir = str(project_root / "configs")
    full_overrides = [f"experiment={eff_experiment}"] + list(overrides)
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="train.yaml", overrides=full_overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(project_root)

        # Apply recovered config keys for Route 1 models unless explicitly overridden on CLI
        target_str = str(cfg.model.net.get("_target_", ""))
        is_r1_net = target_str.endswith("HeteroBayesFusionNet") or target_str.endswith("DetGateFusionNet")
        if recovered_cfg is not None and is_r1_net:
            if target_str.endswith("HeteroBayesFusionNet"):
                from src.models.components.heteroscedastic_fusion import HeteroBayesFusionNet

                valid_init_keys = set(inspect.signature(HeteroBayesFusionNet.__init__).parameters.keys())
            else:
                from src.models.components.heteroscedastic_fusion import DetGateFusionNet

                valid_init_keys = set(inspect.signature(DetGateFusionNet.__init__).parameters.keys())

            for k in _R1_NET_INFERENCE_KEYS:
                if k in recovered_cfg and k in valid_init_keys and not _override_touches_net_key(overrides, k):
                    cfg.model.net[k] = recovered_cfg[k]
            if "fusion_video_scheme" in recovered_cfg and not _override_touches_net_key(overrides, "fusion_config"):
                cfg.model.net.fusion_config.fusion_video_scheme = int(recovered_cfg["fusion_video_scheme"])
            if "video_list" in recovered_cfg and not _override_touches_net_key(overrides, "fusion_config"):
                cfg.model.net.fusion_config.video_indices = [int(c) for c in recovered_cfg["video_list"]]
            elif "video_indices" in recovered_cfg and not _override_touches_net_key(overrides, "fusion_config"):
                cfg.model.net.fusion_config.video_indices = [int(c) for c in recovered_cfg["video_indices"]]
            if "output_size" in recovered_cfg and not _override_touches_net_key(overrides, "fusion_config"):
                cfg.model.net.fusion_config.output_size = int(recovered_cfg["output_size"])

    cfg_split_protocol = (
        str(cfg.data.split_protocol)
        if cfg.get("data") is not None and cfg.data.get("split_protocol") is not None
        else None
    )

    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    net = getattr(model, "net", model)
    net_cfg_info: Dict[str, Any] = {
        "experiment": eff_experiment,
        "net_config_source": net_cfg_source,
        "net_config_path": net_cfg_path,
        "effective_net_config": _snapshot_effective_net_config(net),
    }
    setattr(model, "_r1_net_config_info", net_cfg_info)
    return model, ckpt_dm_hparams, cfg_split_protocol, net_cfg_info


def _load_lightning_ckpt_model(
    experiment: str,
    ckpt_path: str,
    overrides: Sequence[str],
    project_root: Path,
) -> Tuple[nn.Module, Optional[Dict[str, Any]], Optional[str]]:
    model, ckpt_dm_hparams, cfg_split_protocol, _ = _load_lightning_ckpt_model_with_meta(
        experiment, ckpt_path, overrides, project_root, explicit_experiment=True
    )
    return model, ckpt_dm_hparams, cfg_split_protocol


def _infer_experiment_from_ckpt(ckpt_path: Path, default_experiment: str) -> str:
    """Infer experiment name from checkpoint config / state_dict when no ``exp::`` prefix is given."""
    if default_experiment not in ("proto_b_r1_hetero_bayes", "proto_b_r1_det_gate"):
        return default_experiment
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("r1_net_config"), dict):
            cls_name = ckpt["r1_net_config"].get("net_class")
            if cls_name == "DetGateFusionNet":
                return "proto_b_r1_det_gate"
            if cls_name == "HeteroBayesFusionNet":
                return (
                    "proto_b_r1_hetero_v2"
                    if ckpt["r1_net_config"].get("use_wifi_energy_deficit_cue")
                    else "proto_b_r1_hetero_bayes"
                )
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if isinstance(sd, dict) and any("wifi_ref_log_energy" in k for k in sd.keys()):
            if default_experiment == "proto_b_r1_hetero_bayes":
                return "proto_b_r1_hetero_v2"
    except Exception:
        pass
    return default_experiment


def _load_model_spec_with_meta(
    spec: str,
    *,
    default_experiment: str,
    extra_overrides: Sequence[str],
    project_root: Path,
) -> Tuple[str, nn.Module, Optional[Dict[str, Any]], Optional[str], Path, Dict[str, Any]]:
    """Parse ``ckpt_path`` or ``experiment::ckpt_path`` with full config recovery metadata."""
    if "::" in spec:
        exp_name, ckpt_path = spec.split("::", 1)
        resolved = resolve_ckpt_path(ckpt_path, project_root)
        explicit_exp = True
    else:
        resolved = resolve_ckpt_path(spec, project_root)
        exp_name = default_experiment
        explicit_exp = False
    model, ckpt_dm_hparams, cfg_split_protocol, net_cfg_info = _load_lightning_ckpt_model_with_meta(
        exp_name, str(resolved), extra_overrides, project_root, explicit_experiment=explicit_exp
    )
    return str(net_cfg_info["experiment"]), model, ckpt_dm_hparams, cfg_split_protocol, resolved, net_cfg_info


def _load_model_spec(
    spec: str,
    *,
    default_experiment: str,
    extra_overrides: Sequence[str],
    project_root: Path,
) -> Tuple[str, nn.Module, Optional[Dict[str, Any]], Optional[str], Path]:
    """Parse ``ckpt_path`` or ``experiment::ckpt_path`` into ``(label, model, dm_hparams, cfg_proto, resolved_path)``."""
    exp_name, model, ckpt_dm_hparams, cfg_split_protocol, resolved, _ = _load_model_spec_with_meta(
        spec,
        default_experiment=default_experiment,
        extra_overrides=extra_overrides,
        project_root=project_root,
    )
    return exp_name, model, ckpt_dm_hparams, cfg_split_protocol, resolved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic 2D asymmetric degradation grid evaluator for HDANet Route 1."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument("--wifi-file", type=str, default="des_maps_wifi_fz15_sigma2_bs1_sw60.mat")
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--img-dir", type=str, default="imgdata")
    parser.add_argument("--video-prefix", type=str, default="crop")
    parser.add_argument("--r1-wifi-dir", type=str, default=None, help="Directory holding R1_desmaps_raps *.mat files")
    parser.add_argument("--strict-r1", action="store_true", help="Fail if any requested R1 WiFi file is missing")
    parser.add_argument(
        "--split-protocol",
        choices=["legacy_swap", "contiguous_guard"],
        default="contiguous_guard",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--fusion-video-scheme", type=int, default=3)
    parser.add_argument("--video-list", type=int, nargs="+", default=[3, 5, 4, 2, 1])
    parser.add_argument("--wifi-ckpt", type=str, default=None, help="Optional unimodal DetectionLeNet ckpt for B0/SimpleAvg")
    parser.add_argument("--video-ckpts", type=str, nargs="*", default=None, help="Optional unimodal DetectionResNet34 ckpts for B0/SimpleAvg")
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--b1-ckpt", type=str, default=None, help="B1 HDANet checkpoint (path or exp::path)")
    parser.add_argument("--b2-ckpt", type=str, default=None, help="B2 MatchedNoWiFi checkpoint (path or exp::path)")
    parser.add_argument("--det-gate-ckpt", type=str, default=None, help="DetGate checkpoint (path or exp::path)")
    parser.add_argument("--hetero-bayes-ckpt", type=str, default=None, help="HeteroBayes checkpoint (path or exp::path)")
    parser.add_argument("--override", "-o", action="append", default=[], help="Extra Hydra override (repeatable)")
    parser.add_argument("--norm-mode", type=str, default=DEFAULT_VIDEO_NORM_MODE)
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument(
        "--save-calibration-npz",
        type=str,
        default=None,
        help="Optional .npz path saving per-frame visual & WiFi calibration arrays.",
    )
    args = parser.parse_args()

    # Fail fast when --strict-r1 is requested without directory or required R1 MAT files (P2-1)
    if args.strict_r1:
        if not args.r1_wifi_dir:
            raise ValueError("--strict-r1 requires --r1-wifi-dir to be specified.")
        for reg_name, fname in R1_WIFI_FILENAMES.items():
            fpath = os.path.join(args.r1_wifi_dir, fname)
            if not os.path.exists(fpath):
                raise FileNotFoundError(
                    f"--strict-r1 missing required WiFi file for {reg_name}: {fpath}"
                )

    project_root = Path(__file__).resolve().parents[1]
    device = resolve_device(args.device)

    data_dir = args.data_dir
    trainidx, testidx = load_split_indices(os.path.join(data_dir, args.index_file))
    allowed_history_indices: Optional[List[int]] = None
    min_guard_gap_sec: Optional[int] = None
    if args.split_protocol == "legacy_swap":
        if args.split == "val":
            raise ValueError("legacy_swap has no separate val split.")
        split_idx = testidx
        min_guard_gap_sec = compute_min_guard_gap_sec(split_idx.tolist(), trainidx.tolist())
    else:
        tr_idx, va_idx, te_idx = get_protocol_b_splits()
        guard_idx = blocks_to_indices(PROTOCOL_B_GUARD_BLOCKS)
        split_idx = va_idx if args.split == "val" else te_idx
        other_idx = (
            np.concatenate([tr_idx, te_idx])
            if args.split == "val"
            else np.concatenate([tr_idx, va_idx])
        )
        min_guard_gap_sec = compute_min_guard_gap_sec(split_idx.tolist(), other_idx.tolist())
        # Strictly exclude train and the opposite eval split from freeze_lag30 history.
        allowed_history_indices = sorted(
            set(int(i) for i in split_idx.tolist()) | set(int(i) for i in guard_idx.tolist())
        )

    labels_all = load_labels_array(os.path.join(data_dir, args.label_file))
    raw_gt = scio.loadmat(os.path.join(data_dir, args.label_file))["gt_counts"]
    targets = labels_all[split_idx]
    gt_total_raw = raw_gt[split_idx, 5]

    img_data_dir = os.path.join(data_dir, args.img_dir)
    full_cam_arrays = [
        reconstruct_full_video(
            img_data_dir, args.video_prefix, int(args.video_list[i]), trainidx, testidx
        )
        for i in range(args.fusion_video_scheme)
    ]
    full_video_np = np.ascontiguousarray(np.concatenate(full_cam_arrays, axis=1))
    video_clean = torch.from_numpy(np.ascontiguousarray(full_video_np[split_idx])).float()
    full_video_clean = (
        torch.from_numpy(full_video_np).float()
        if args.split_protocol == "contiguous_guard"
        else None
    )

    # Load WiFi regimes (clean + optional real R1 reduced-AP maps)
    wifi_clean_all = load_wifi_array(os.path.join(data_dir, args.wifi_file))
    wifi_by_regime: Dict[str, torch.Tensor] = {
        "wifi_clean_14ap": torch.from_numpy(np.ascontiguousarray(wifi_clean_all[split_idx])).float()
    }
    missing_wifi: List[str] = []
    if args.r1_wifi_dir:
        for reg_name, fname in R1_WIFI_FILENAMES.items():
            fpath = os.path.join(args.r1_wifi_dir, fname)
            if os.path.exists(fpath):
                arr = load_wifi_array(fpath)
                if len(arr) <= int(split_idx.max()):
                    raise AssertionError(
                        f"R1 WiFi file {fpath} has length {len(arr)}, insufficient for max idx {int(split_idx.max())}"
                    )
                wifi_by_regime[reg_name] = torch.from_numpy(
                    np.ascontiguousarray(arr[split_idx])
                ).float()
            else:
                if args.strict_r1:
                    raise FileNotFoundError(f"Missing required R1 WiFi file: {fpath}")
                missing_wifi.append(reg_name)
    else:
        missing_wifi.extend(list(R1_WIFI_FILENAMES.keys()))

    # Load fusion models
    runners: List[ModelRunner] = []
    loaded_lenet: Optional[nn.Module] = None
    loaded_resnets: Optional[nn.ModuleList] = None

    ckpt_sha256: Dict[str, str] = {}
    net_config_source: Dict[str, str] = {}
    effective_net_config: Dict[str, Dict[str, Any]] = {}
    ckpt_specs = [
        ("B1_hdanet", args.b1_ckpt, "proto_b_hdanet"),
        ("B2_matched_nowifi", args.b2_ckpt, "proto_b_matched_nowifi"),
        ("DetGate", args.det_gate_ckpt, "proto_b_r1_det_gate"),
        ("HeteroBayes", args.hetero_bayes_ckpt, "proto_b_r1_hetero_bayes"),
    ]
    for label, spec, default_exp in ckpt_specs:
        if not spec:
            continue
        _, mod, ckpt_dm_hparams, cfg_split_protocol, resolved_ckpt, net_cfg_info = _load_model_spec_with_meta(
            spec,
            default_experiment=default_exp,
            extra_overrides=args.override,
            project_root=project_root,
        )
        ckpt_sha256[label] = compute_file_sha256(resolved_ckpt)
        net_config_source[label] = str(net_cfg_info["net_config_source"])
        effective_net_config[label] = dict(net_cfg_info["effective_net_config"])
        validate_checkpoint_eval_contract(
            model_name=label,
            model=mod,
            eval_video_list=args.video_list,
            eval_fusion_video_scheme=args.fusion_video_scheme,
            eval_split_protocol=args.split_protocol,
            ckpt_dm_hparams=ckpt_dm_hparams,
            cfg_split_protocol=cfg_split_protocol,
        )
        net = getattr(mod, "net", mod)
        if loaded_lenet is None and hasattr(net, "lenet") and hasattr(net, "resnet_models"):
            loaded_lenet = net.lenet
            loaded_resnets = net.resnet_models
        runners.append(make_fusion_runner(label, mod, device=device, batch_size=args.batch_size))

    # Build B0_wifi, B0_vis, SimpleAvg runners
    expected_proto = "contiguous_guard" if args.split_protocol == "contiguous_guard" else None
    if args.wifi_ckpt and args.video_ckpts:
        wifi_resolved = resolve_ckpt_path(args.wifi_ckpt, project_root)
        ckpt_sha256["B0_wifi"] = compute_file_sha256(wifi_resolved)
        for i in range(int(args.fusion_video_scheme)):
            cam_id = int(args.video_list[i])
            cam_path = _resolve_video_ckpt_path(
                list(args.video_ckpts),
                cam_id,
                expected_split_protocol=expected_proto,
            )
            cam_resolved = resolve_ckpt_path(cam_path, project_root)
            ckpt_sha256[f"B0_video_v{cam_id}"] = compute_file_sha256(cam_resolved)
        lenet, _ = load_wifi_backbone(
            {
                "pretrained_path": args.wifi_ckpt,
                "freeze": True,
                "use_attention": args.use_attention,
                "expected_split_protocol": expected_proto,
            }
        )
        resnets, _ = load_video_backbones(
            video_config={
                "pretrained_list": list(args.video_ckpts),
                "freeze": True,
                "use_attention": args.use_attention,
                "expected_split_protocol": expected_proto,
            },
            fusion_video_scheme=args.fusion_video_scheme,
            video_list=args.video_list,
        )
        unimodal_runners = make_unimodal_and_simple_avg_runners(
            lenet,
            resnets,
            video_list=args.video_list,
            fusion_video_scheme=args.fusion_video_scheme,
            device=device,
            batch_size=args.batch_size,
        )
        runners = list(unimodal_runners.values()) + runners
    elif loaded_lenet is not None and loaded_resnets is not None:
        unimodal_runners = make_unimodal_and_simple_avg_runners(
            loaded_lenet,
            loaded_resnets,
            video_list=args.video_list,
            fusion_video_scheme=args.fusion_video_scheme,
            device=device,
            batch_size=args.batch_size,
        )
        runners = list(unimodal_runners.values()) + runners

    if not runners:
        raise ValueError(
            "No models configured for evaluation. Provide at least one of --wifi-ckpt/--video-ckpts "
            "or --b1-ckpt / --b2-ckpt / --det-gate-ckpt / --hetero-bayes-ckpt."
        )

    report = run_degradation_grid_evaluation(
        wifi_by_regime=wifi_by_regime,
        video_clean=video_clean,
        targets=targets,
        gt_total_raw=gt_total_raw,
        runners=runners,
        video_list=args.video_list,
        fusion_video_scheme=args.fusion_video_scheme,
        norm_mode=args.norm_mode,
        eval_seed=args.eval_seed,
        missing_wifi_regimes=missing_wifi,
        frame_indices=split_idx.tolist(),
        full_video_clean=full_video_clean,
        allowed_history_indices=allowed_history_indices,
        save_calibration_npz=args.save_calibration_npz,
        meta={
            "split_protocol": args.split_protocol,
            "split": args.split,
            "min_guard_gap_sec": min_guard_gap_sec,
            "checkpoint_sha256": ckpt_sha256,
            "net_config_source": net_config_source,
            "effective_net_config": effective_net_config,
            "wifi_file": args.wifi_file,
            "r1_wifi_dir": args.r1_wifi_dir,
        },
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved R1 degradation grid report to {out_path}")


if __name__ == "__main__":
    main()
