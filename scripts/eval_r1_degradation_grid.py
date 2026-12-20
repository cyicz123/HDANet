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
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as scio
import scipy.stats
import torch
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
from src.models.components.pretrained_utils import load_video_backbones, load_wifi_backbone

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
    scope_slots: Sequence[int],
    scope_camera_ids: Sequence[int],
    norm_mode: str,
    eval_seed: int,
    cam_slot_for_cal: int = 0,
) -> Dict[str, Any]:
    """Compute Spearman rho(sigma_v, severity) and AUROC(degraded vs clean) on 5-level sweeps."""
    sigma_runners = [r for r in runners if r.has_sigma_v]
    if not sigma_runners:
        return {}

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

    results: Dict[str, Any] = {}
    for runner in sigma_runners:
        model_cal: Dict[str, Any] = {}
        clean_out = runner.predict_fn(wifi_clean, video_clean)
        clean_lvv = clean_out["log_var_v"]
        if clean_lvv is None or clean_lvv.shape[1] <= cam_slot_for_cal:
            continue
        clean_sigma = np.exp(0.5 * np.clip(clean_lvv[:, cam_slot_for_cal], -20.0, 20.0))

        for sweep_name, level_pairs in sweep_videos.items():
            all_sigmas: List[np.ndarray] = []
            all_sevs: List[np.ndarray] = []
            level_means: List[Dict[str, float]] = []
            degraded_sigmas: List[np.ndarray] = []

            for idx, (sev, v_deg) in enumerate(level_pairs):
                out = runner.predict_fn(wifi_clean, v_deg)
                lvv = out["log_var_v"]
                assert lvv is not None
                sig = np.exp(0.5 * np.clip(lvv[:, cam_slot_for_cal], -20.0, 20.0))
                all_sigmas.append(sig)
                all_sevs.append(np.full_like(sig, fill_value=float(sev), dtype=np.float64))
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

            model_cal[sweep_name] = {
                "spearman_rho": compute_spearman_rho(cat_sig, cat_sev),
                "auroc_degraded_vs_clean": compute_auroc(auroc_scores, auroc_labels),
                "levels": level_means,
            }

        # Blackout vs clean AUROC
        blk_out = runner.predict_fn(wifi_clean, blackout_video)
        blk_lvv = blk_out["log_var_v"]
        assert blk_lvv is not None
        blk_sigma = np.exp(0.5 * np.clip(blk_lvv[:, cam_slot_for_cal], -20.0, 20.0))
        model_cal["unseen_blackout"] = {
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
        results[runner.name] = model_cal

    return results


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
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the full deterministic 2D degradation grid evaluation and return JSON-ready dict."""
    if "wifi_clean_14ap" not in wifi_by_regime:
        raise ValueError("wifi_by_regime must include 'wifi_clean_14ap'.")

    active_cams = [int(c) for c in list(video_list)[: int(fusion_video_scheme)]]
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
    wifi_clean = wifi_by_regime["wifi_clean_14ap"]

    report: Dict[str, Any] = {
        "meta": {
            "eval_seed": int(eval_seed),
            "norm_mode": str(norm_mode),
            "fusion_video_scheme": int(fusion_video_scheme),
            "video_list": [int(c) for c in video_list],
            "active_cameras": active_cams,
            "freeze_boundary_rule": str(freeze_boundary_rule),
            "num_samples": int(len(targets_np)),
            "models": [r.name for r in runners],
            "wifi_regimes_evaluated": list(wifi_by_regime.keys()),
            "wifi_regimes_missing": list(missing_wifi_regimes or []),
            "scopes": {k: [int(s) for s in v] for k, v in scopes.items()},
            **(meta or {}),
        },
        "visual_regimes": {},
        "wireless_regimes": {},
        "grid_2d": {},
        "calibration": {},
    }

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
        report["calibration"][scope_name] = _evaluate_calibration_sweeps(
            video_clean=video_clean,
            wifi_clean=wifi_clean,
            runners=runners,
            scope_slots=scope_slots,
            scope_camera_ids=scope_camera_ids,
            norm_mode=norm_mode,
            eval_seed=eval_seed,
            cam_slot_for_cal=cam_slot_cal,
        )

    return report


def _load_lightning_ckpt_model(
    experiment: str,
    ckpt_path: str,
    overrides: Sequence[str],
    project_root: Path,
) -> Tuple[nn.Module, Optional[Dict[str, Any]], Optional[str]]:
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import open_dict

    config_dir = str(project_root / "configs")
    full_overrides = [f"experiment={experiment}"] + list(overrides)
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="train.yaml", overrides=full_overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(project_root)

    cfg_split_protocol = (
        str(cfg.data.split_protocol)
        if cfg.get("data") is not None and cfg.data.get("split_protocol") is not None
        else None
    )

    model = hydra.utils.instantiate(cfg.model)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    ckpt_dm_hparams = (
        dict(ckpt["datamodule_hyper_parameters"])
        if isinstance(ckpt, dict) and isinstance(ckpt.get("datamodule_hyper_parameters"), dict)
        else None
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, ckpt_dm_hparams, cfg_split_protocol


def _load_model_spec(
    spec: str,
    *,
    default_experiment: str,
    extra_overrides: Sequence[str],
    project_root: Path,
) -> Tuple[str, nn.Module, Optional[Dict[str, Any]], Optional[str]]:
    """Parse ``ckpt_path`` or ``experiment::ckpt_path`` into ``(label, model, dm_hparams, cfg_proto)``."""
    if "::" in spec:
        exp_name, ckpt_path = spec.split("::", 1)
    else:
        exp_name, ckpt_path = default_experiment, spec
    model, ckpt_dm_hparams, cfg_split_protocol = _load_lightning_ckpt_model(
        exp_name, ckpt_path, extra_overrides, project_root
    )
    return exp_name, model, ckpt_dm_hparams, cfg_split_protocol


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
    if args.split_protocol == "legacy_swap":
        if args.split == "val":
            raise ValueError("legacy_swap has no separate val split.")
        split_idx = testidx
    else:
        _, va_idx, te_idx = get_protocol_b_splits()
        guard_idx = blocks_to_indices(PROTOCOL_B_GUARD_BLOCKS)
        split_idx = va_idx if args.split == "val" else te_idx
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

    ckpt_specs = [
        ("B1_hdanet", args.b1_ckpt, "proto_b_hdanet"),
        ("B2_matched_nowifi", args.b2_ckpt, "proto_b_matched_nowifi"),
        ("DetGate", args.det_gate_ckpt, "proto_b_r1_det_gate"),
        ("HeteroBayes", args.hetero_bayes_ckpt, "proto_b_r1_hetero_bayes"),
    ]
    for label, spec, default_exp in ckpt_specs:
        if not spec:
            continue
        _, mod, ckpt_dm_hparams, cfg_split_protocol = _load_model_spec(
            spec,
            default_experiment=default_exp,
            extra_overrides=args.override,
            project_root=project_root,
        )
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
        meta={
            "split_protocol": args.split_protocol,
            "split": args.split,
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
