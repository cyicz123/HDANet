"""Standalone counterfactual 7-way (+5-way DetGate) gain-swap evaluator for Route 1.

Runs ONE forward pass of the frozen modality heads per 2D asymmetric degradation grid cell
and evaluates all gain/variance rules side-by-side on the EXACT same head predictions.

Pure PyTorch / NumPy / SciPy (NO ``cv2``, NO ``sklearn``, NO ``torch.seed()``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as scio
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
from scripts.eval_r1_degradation_grid import (
    DEFAULT_GRID_VISUAL_REGIMES,
    DEFAULT_GRID_WIFI_REGIMES,
    R1_WIFI_FILENAMES,
    _deterministic_seed,
    _load_model_spec_with_meta,
    compute_file_sha256,
    compute_indices_sha256,
    compute_min_guard_gap_sec,
    get_git_provenance_info,
    resolve_device,
    resolve_single_cam_v3_slot,
    validate_checkpoint_eval_contract,
    verify_gt_identity,
)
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
    DEFAULT_VIDEO_NORM_MODE,
    apply_test_visual_regime,
)
from src.models.components.heteroscedastic_fusion import (
    bayesian_inverse_variance_fusion,
    compute_gain_alpha,
)

HB_GAIN_SWAP_RULES: Tuple[str, ...] = (
    "identity",
    "pooled_ratio",
    "equal_weight_ridge",
    "mean_precision_ridge",
    "shuffled_precision_ridge",
    "precision_ridge_raw_var",
    "precision_ridge_scaled_var",
)

DETGATE_GAIN_SWAP_RULES: Tuple[str, ...] = (
    "detgate_identity",
    "detgate_pooled_ratio",
    "detgate_equal_ridge",
    "detgate_gate_weight_ridge",
    "detgate_with_hb_precision_ridge",
)


def _compute_rule_metrics(
    *,
    preds: np.ndarray,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    video_list: Sequence[int],
    fusion_video_scheme: int,
    alpha_t: np.ndarray,
    alpha_min: float,
    alpha_max: float,
    bound_tol: float = 1e-5,
) -> Dict[str, Any]:
    base = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=video_list,
        fusion_video_scheme=fusion_video_scheme,
    )
    m = base["metrics"]
    unseen_indices = [int(z[1:]) - 1 for z in base["unseen_zones"]]
    d_val = float(sum(m[f"s{i + 1}_mae"] for i in unseen_indices))
    u_val = float(m["unseen_mae"])
    s_val = float(m["sum_zone_mae"])
    t_val = float(m["total_mae"])
    blind_cancel_pct = float(100.0 * (d_val - u_val) / d_val) if d_val > 0.0 else 0.0
    scene_cancel_pct = float(100.0 * (s_val - t_val) / s_val) if s_val > 0.0 else 0.0

    alpha_1d = np.asarray(alpha_t, dtype=np.float64).reshape(-1)
    low_hit = np.abs(alpha_1d - float(alpha_min)) <= bound_tol
    high_hit = np.abs(alpha_1d - float(alpha_max)) <= bound_tol
    bound_hit = low_hit | high_hit

    return {
        "S": s_val,
        "T": t_val,
        "S1": float(m["s1_mae"]),
        "S2": float(m["s2_mae"]),
        "S3": float(m["s3_mae"]),
        "S4": float(m["s4_mae"]),
        "S5": float(m["s5_mae"]),
        "U": u_val,
        "D": d_val,
        "cancel_pct": scene_cancel_pct,
        "scene_cancel_pct": scene_cancel_pct,
        "blind_cancel_pct": blind_cancel_pct,
        "alpha_mean": float(np.mean(alpha_1d)),
        "alpha_std": float(np.std(alpha_1d)),
        "alpha_low_hit_rate": float(np.mean(low_hit)),
        "alpha_high_hit_rate": float(np.mean(high_hit)),
        "alpha_bound_hit_rate": float(np.mean(bound_hit)),
    }


@torch.no_grad()
def _extract_hb_heads(
    net: nn.Module,
    wifi_cpu: torch.Tensor,
    video_cpu: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Run ONE forward pass of frozen HeteroBayes heads, keeping tensors on inference ``device``."""
    lv_min = float(getattr(net, "log_var_min", -4.0))
    lv_max = float(getattr(net, "log_var_max", 6.0))
    n = int(wifi_cpu.shape[0])
    mu_v_l, lv_v_l, mu_w_l, lv_w_l = [], [], [], []
    net.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        w_b = wifi_cpu[start:end].to(device)
        v_b = video_cpu[start:end].to(device)
        mu_v, raw_s_v, mu_w, raw_s_w = net._encode_heads((w_b, v_b))
        lv_v = torch.clamp(raw_s_v, min=lv_min, max=lv_max)
        lv_w = torch.clamp(raw_s_w, min=lv_min, max=lv_max)
        mu_v_l.append(mu_v.detach())
        lv_v_l.append(lv_v.detach())
        mu_w_l.append(mu_w.detach())
        lv_w_l.append(lv_w.detach())
    return {
        "mu_v": torch.cat(mu_v_l, dim=0),
        "log_var_v": torch.cat(lv_v_l, dim=0),
        "mu_w": torch.cat(mu_w_l, dim=0),
        "log_var_w": torch.cat(lv_w_l, dim=0),
    }


@torch.no_grad()
def _extract_detgate_heads(
    net: nn.Module,
    wifi_cpu: torch.Tensor,
    video_cpu: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Run ONE forward pass of frozen DetGate heads, keeping tensors on inference ``device``."""
    n = int(wifi_cpu.shape[0])
    mu_v_l, g_v_l, mu_w_l = [], [], []
    visible_zone_indices = list(net.visible_zone_indices)
    net.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        w_b = wifi_cpu[start:end].to(device)
        v_b = video_cpu[start:end].to(device)
        mu_v, gate_logit_v, mu_w, gate_logit_w = net._encode_heads((w_b, v_b))
        g_cols = [
            torch.sigmoid(gate_logit_v[:, k] - gate_logit_w[:, z])
            for k, z in enumerate(visible_zone_indices)
        ]
        g_v = torch.stack(g_cols, dim=1) if g_cols else mu_w.new_empty((end - start, 0))
        mu_v_l.append(mu_v.detach())
        g_v_l.append(g_v.detach())
        mu_w_l.append(mu_w.detach())
    return {
        "mu_v": torch.cat(mu_v_l, dim=0),
        "vis_weights": torch.cat(g_v_l, dim=0),
        "mu_w": torch.cat(mu_w_l, dim=0),
    }


def _apply_detgate_alpha(
    mu_v: torch.Tensor,
    vis_weights: torch.Tensor,
    mu_w: torch.Tensor,
    alpha_t: torch.Tensor,
    visible_zone_indices: Sequence[int],
    output_size: int = 5,
) -> torch.Tensor:
    mu_w_cal = alpha_t * mu_w
    zone_to_slot = {int(z): k for k, z in enumerate(visible_zone_indices)}
    cols: List[torch.Tensor] = []
    for z in range(output_size):
        if z in zone_to_slot:
            k = zone_to_slot[z]
            g_z = vis_weights[:, k]
            cols.append(g_z * mu_v[:, k] + (1.0 - g_z) * mu_w_cal[:, z])
        else:
            cols.append(mu_w_cal[:, z])
    return torch.stack(cols, dim=1)


def _evaluate_hb_rules(
    heads: Dict[str, torch.Tensor],
    *,
    visible_zone_indices: List[int],
    output_size: int,
    log_var_min: float,
    log_var_max: float,
    lambda_alpha: float,
    alpha_min: float,
    alpha_max: float,
    equal_ridge_weight: float,
    eps_alpha: float,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Evaluate all 7 HB counterfactual rules on identical frozen head tensors."""
    mu_v = heads["mu_v"]
    log_var_v = heads["log_var_v"]
    mu_w = heads["mu_w"]
    log_var_w = heads["log_var_w"]
    mu_w_vis = mu_w[:, visible_zone_indices]
    tau_v = torch.exp(-log_var_v)
    tau_v_shuffled = torch.roll(tau_v, shifts=-1, dims=1) if tau_v.shape[1] > 1 else tau_v

    alpha_identity = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="identity",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_pooled = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="pooled_ratio",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_equal = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="equal_weight_ridge",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_mean_prec = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="mean_precision_ridge", weights=tau_v,
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_shuf_prec = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="precision_ridge", weights=tau_v_shuffled,
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_prec = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="precision_ridge", weights=tau_v,
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )

    def _fuse_raw(alpha: torch.Tensor) -> torch.Tensor:
        preds, _, _ = bayesian_inverse_variance_fusion(
            mu_v=mu_v,
            log_var_v=log_var_v,
            mu_w_cal=alpha * mu_w,
            log_var_w=log_var_w,
            visible_zone_indices=visible_zone_indices,
            output_size=output_size,
            log_var_min=log_var_min,
            log_var_max=log_var_max,
        )
        return preds

    log_var_w_eff = log_var_w + 2.0 * torch.log(alpha_prec)
    lv_w_min = log_var_min + 2.0 * math.log(alpha_min)
    lv_w_max = log_var_max + 2.0 * math.log(alpha_max)
    preds_scaled, _, _ = bayesian_inverse_variance_fusion(
        mu_v=mu_v,
        log_var_v=log_var_v,
        mu_w_cal=alpha_prec * mu_w,
        log_var_w=log_var_w_eff,
        visible_zone_indices=visible_zone_indices,
        output_size=output_size,
        log_var_min=log_var_min,
        log_var_max=log_var_max,
        log_var_w_min=lv_w_min,
        log_var_w_max=lv_w_max,
    )

    outputs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "identity": (_fuse_raw(alpha_identity), alpha_identity),
        "pooled_ratio": (_fuse_raw(alpha_pooled), alpha_pooled),
        "equal_weight_ridge": (_fuse_raw(alpha_equal), alpha_equal),
        "mean_precision_ridge": (_fuse_raw(alpha_mean_prec), alpha_mean_prec),
        "shuffled_precision_ridge": (_fuse_raw(alpha_shuf_prec), alpha_shuf_prec),
        "precision_ridge_raw_var": (_fuse_raw(alpha_prec), alpha_prec),
        "precision_ridge_scaled_var": (preds_scaled, alpha_prec),
    }
    return outputs, alpha_prec


def _evaluate_detgate_rules(
    dg_heads: Dict[str, torch.Tensor],
    hb_alpha_prec: torch.Tensor,
    *,
    visible_zone_indices: List[int],
    output_size: int,
    lambda_alpha: float,
    alpha_min: float,
    alpha_max: float,
    equal_ridge_weight: float,
    eps_alpha: float,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Evaluate all 5 DetGate counterfactual rules on identical frozen DetGate head tensors."""
    mu_v = dg_heads["mu_v"]
    vis_weights = dg_heads["vis_weights"]
    mu_w = dg_heads["mu_w"]
    mu_w_vis = mu_w[:, visible_zone_indices]

    alpha_id = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="identity",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_pooled = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="pooled_ratio",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_equal = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="equal_weight_ridge",
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )
    alpha_gate = compute_gain_alpha(
        mu_v, mu_w_vis, gain_mode="gate_weight_ridge", weights=vis_weights,
        lambda_alpha=lambda_alpha, alpha_min=alpha_min, alpha_max=alpha_max,
        equal_ridge_weight=equal_ridge_weight, eps_alpha=eps_alpha,
    )

    return {
        "detgate_identity": (
            _apply_detgate_alpha(mu_v, vis_weights, mu_w, alpha_id, visible_zone_indices, output_size),
            alpha_id,
        ),
        "detgate_pooled_ratio": (
            _apply_detgate_alpha(mu_v, vis_weights, mu_w, alpha_pooled, visible_zone_indices, output_size),
            alpha_pooled,
        ),
        "detgate_equal_ridge": (
            _apply_detgate_alpha(mu_v, vis_weights, mu_w, alpha_equal, visible_zone_indices, output_size),
            alpha_equal,
        ),
        "detgate_gate_weight_ridge": (
            _apply_detgate_alpha(mu_v, vis_weights, mu_w, alpha_gate, visible_zone_indices, output_size),
            alpha_gate,
        ),
        "detgate_with_hb_precision_ridge": (
            _apply_detgate_alpha(mu_v, vis_weights, mu_w, hb_alpha_prec, visible_zone_indices, output_size),
            hb_alpha_prec,
        ),
    }


def _aggregate_summary(
    grid_by_scope: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    rule_names: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate clean, V3_grid_mean, AllCam_grid_mean, and mean metrics per rule."""
    scalar_keys = (
        "S", "T", "S3", "S4", "S5", "U", "D",
        "cancel_pct", "scene_cancel_pct", "blind_cancel_pct",
        "alpha_mean", "alpha_low_hit_rate", "alpha_high_hit_rate", "alpha_bound_hit_rate",
    )
    summary: Dict[str, Dict[str, Any]] = {}
    for rule in rule_names:
        v3_cells = list(grid_by_scope.get("single_cam_v3", {}).values())
        all_cells = list(grid_by_scope.get("all_cams", {}).values())
        v3_rule = [c[rule] for c in v3_cells if rule in c]
        all_rule = [c[rule] for c in all_cells if rule in c]
        pooled_rule = v3_rule + all_rule

        entry: Dict[str, Any] = {
            "V3_grid_mean": float(np.mean([r["S"] for r in v3_rule])) if v3_rule else None,
            "AllCam_grid_mean": float(np.mean([r["S"] for r in all_rule])) if all_rule else None,
        }
        for key in scalar_keys:
            vals = [r[key] for r in pooled_rule if r.get(key) is not None]
            entry[f"grid_mean_{key}"] = float(np.mean(vals)) if vals else None

        # Clean cell convenience copy
        clean_cell = grid_by_scope.get("single_cam_v3", {}).get("clean__wifi_clean_14ap", {}).get(rule)
        if clean_cell is not None:
            for key in scalar_keys:
                entry[key] = clean_cell[key]
        elif pooled_rule:
            for key in scalar_keys:
                entry[key] = entry[f"grid_mean_{key}"]
        summary[rule] = entry
    return summary


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format a concise Markdown summary table for the gain-swap evaluation."""
    meta = report["meta"]
    lines = [
        "# Route 1 Counterfactual Gain-Swap Report",
        "",
        f"- **Split**: `{meta.get('split_protocol')}` / `{meta.get('split')}` (`N={meta.get('num_samples')}`, `min_guard_gap_sec={meta.get('min_guard_gap_sec')}`)",
        f"- **Active cameras**: `{meta.get('active_cameras')}` -> zone indices `{meta.get('active_zone_indices')}`",
        f"- **Gain params**: `lambda_alpha={meta.get('lambda_alpha')}`, `alpha=[{meta.get('alpha_min')}, {meta.get('alpha_max')}]`, `equal_ridge_weight={meta.get('equal_ridge_weight')}`, `eps_alpha={meta.get('eps_alpha')}`",
        f"- **GT identity verified**: `{meta.get('gt_identity_verified')}` | **Git HEAD**: `{str(meta.get('code_git_head', 'unknown'))[:10]}` (dirty=`{meta.get('code_git_dirty')}`, verified=`{meta.get('code_git_verified')}`)",
        f"- **Split SHA256**: `{str(meta.get('split_indices_sha256', ''))[:16]}...`",
        "",
        "## Summary (Grid Means & Clean Cell)",
        "",
        "| Rule | V3_grid_mean | AllCam_grid_mean | Clean S | Clean T | Clean S3 | Clean S4 | Clean S5 | Clean U | Clean D | Cancel% | BlindCancel% | alpha_mean | bound_hit% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Any, digits: int = 3) -> str:
        return "n/a" if v is None else f"{float(v):.{digits}f}"

    for rule, s in report["summary"].items():
        bound_pct = None if s.get("grid_mean_alpha_bound_hit_rate") is None else 100.0 * s["grid_mean_alpha_bound_hit_rate"]
        lines.append(
            f"| `{rule}` | {_fmt(s.get('V3_grid_mean'))} | {_fmt(s.get('AllCam_grid_mean'))} "
            f"| {_fmt(s.get('S'))} | {_fmt(s.get('T'))} | {_fmt(s.get('S3'))} | {_fmt(s.get('S4'))} | {_fmt(s.get('S5'))} "
            f"| {_fmt(s.get('U'))} | {_fmt(s.get('D'))} | {_fmt(s.get('cancel_pct'), 2)}% | {_fmt(s.get('blind_cancel_pct'), 2)}% "
            f"| {_fmt(s.get('grid_mean_alpha_mean'))} | {_fmt(bound_pct, 2)}% |"
        )
    lines.append("")
    return "\n".join(lines)


def run_gain_swap_evaluation(
    *,
    hb_model: nn.Module,
    dg_model: Optional[nn.Module] = None,
    wifi_by_regime: Dict[str, torch.Tensor],
    video_clean: torch.Tensor,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    video_list: Sequence[int] = (3, 5, 4, 2, 1),
    fusion_video_scheme: int = 3,
    scopes: Optional[Dict[str, Sequence[int]]] = None,
    grid_visual_regimes: Sequence[str] = DEFAULT_GRID_VISUAL_REGIMES,
    grid_wifi_regimes: Sequence[str] = DEFAULT_GRID_WIFI_REGIMES,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    eval_seed: int = 12345,
    lambda_alpha: Optional[float] = None,
    alpha_min: Optional[float] = None,
    alpha_max: Optional[float] = None,
    equal_ridge_weight: float = 0.25,
    eps_alpha: float = 1.0,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    frame_indices: Optional[Sequence[int]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the 7-way (+ optional 5-way DetGate) counterfactual gain-swap evaluation."""
    if "wifi_clean_14ap" not in wifi_by_regime:
        raise ValueError("wifi_by_regime must include 'wifi_clean_14ap'.")

    hb_net = getattr(hb_model, "net", hb_model)
    dg_net = getattr(dg_model, "net", dg_model) if dg_model is not None else None
    eval_device = device if device is not None else torch.device("cpu")
    hb_net = hb_net.to(eval_device).eval()
    if dg_net is not None:
        dg_net = dg_net.to(eval_device).eval()

    ckpt_gain_params: Dict[str, Any] = {
        "lambda_alpha": float(getattr(hb_net, "lambda_alpha", 10.0)),
        "alpha_min": float(getattr(hb_net, "alpha_min", 0.3)),
        "alpha_max": float(getattr(hb_net, "alpha_max", 3.0)),
        "gain_mode": str(getattr(hb_net, "gain_mode", "precision_ridge")),
        "scale_wifi_var_by_alpha": bool(getattr(hb_net, "scale_wifi_var_by_alpha", False)),
        "use_alpha_calib": bool(getattr(hb_net, "use_alpha_calib", True)),
        "equal_ridge_weight": float(getattr(hb_net, "equal_ridge_weight", 0.25)),
        "eps_alpha": float(getattr(hb_net, "eps_alpha", 1.0)),
        "log_var_min": float(getattr(hb_net, "log_var_min", -4.0)),
        "log_var_max": float(getattr(hb_net, "log_var_max", 6.0)),
    }
    cli_gain_overrides: Dict[str, Any] = {}
    if lambda_alpha is not None:
        cli_gain_overrides["lambda_alpha"] = float(lambda_alpha)
    if alpha_min is not None:
        cli_gain_overrides["alpha_min"] = float(alpha_min)
    if alpha_max is not None:
        cli_gain_overrides["alpha_max"] = float(alpha_max)

    eff_lambda = float(ckpt_gain_params["lambda_alpha"] if lambda_alpha is None else lambda_alpha)
    eff_alpha_min = float(ckpt_gain_params["alpha_min"] if alpha_min is None else alpha_min)
    eff_alpha_max = float(ckpt_gain_params["alpha_max"] if alpha_max is None else alpha_max)
    eff_lv_min = float(ckpt_gain_params["log_var_min"])
    eff_lv_max = float(ckpt_gain_params["log_var_max"])
    eval_gain_params: Dict[str, Any] = {
        "lambda_alpha": eff_lambda,
        "alpha_min": eff_alpha_min,
        "alpha_max": eff_alpha_max,
        "equal_ridge_weight": float(equal_ridge_weight),
        "eps_alpha": float(eps_alpha),
        "log_var_min": eff_lv_min,
        "log_var_max": eff_lv_max,
    }
    output_size = int(getattr(hb_net, "output_size", 5))
    visible_zone_indices = list(hb_net.visible_zone_indices)

    active_cams = [int(c) for c in list(video_list)[: int(fusion_video_scheme)]]
    active_zone_indices = [c - 1 for c in active_cams]
    if scopes is None:
        v3_slot = resolve_single_cam_v3_slot(video_list, fusion_video_scheme, target_cam=3)
        scopes = {
            "single_cam_v3": [v3_slot],
            "all_cams": list(range(fusion_video_scheme)),
        }

    targets_np = np.asarray(targets, dtype=np.float64)
    gt_total_np = np.asarray(gt_total_raw, dtype=np.float64)
    gt_identity_ok = verify_gt_identity(targets_np, gt_total_np)

    timestamps_list = (
        [int(i) for i in frame_indices]
        if frame_indices is not None
        else list(range(int(len(targets_np))))
    )
    project_root = Path(__file__).resolve().parents[1]
    git_head, git_dirty, git_verified = get_git_provenance_info(project_root)

    rules = list(HB_GAIN_SWAP_RULES) + (list(DETGATE_GAIN_SWAP_RULES) if dg_net is not None else [])
    base_meta: Dict[str, Any] = {
        "eval_seed": int(eval_seed),
        "norm_mode": str(norm_mode),
        "fusion_video_scheme": int(fusion_video_scheme),
        "video_list": [int(c) for c in video_list],
        "active_cameras": active_cams,
        "active_zone_indices": active_zone_indices,
        "gt_identity_verified": bool(gt_identity_ok),
        "split_indices_sha256": compute_indices_sha256(timestamps_list),
        "min_guard_gap_sec": None,
        "checkpoint_sha256": {},
        "code_git_head": git_head,
        "code_git_dirty": git_dirty,
        "code_git_verified": bool(git_verified),
        "num_samples": int(len(targets_np)),
        "lambda_alpha": eff_lambda,
        "alpha_min": eff_alpha_min,
        "alpha_max": eff_alpha_max,
        "equal_ridge_weight": float(equal_ridge_weight),
        "eps_alpha": float(eps_alpha),
        "checkpoint_gain_params": ckpt_gain_params,
        "eval_gain_params": eval_gain_params,
        "cli_gain_overrides": cli_gain_overrides,
        "rules": rules,
        "wifi_regimes_evaluated": [w for w in grid_wifi_regimes if w in wifi_by_regime],
        "visual_regimes_evaluated": list(grid_visual_regimes),
        "scopes": {k: [int(s) for s in v] for k, v in scopes.items()},
    }
    if meta:
        base_meta.update(meta)

    grid_2d: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    head_cache: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = {}

    for scope_name, scope_slots in scopes.items():
        scope_camera_ids = [active_cams[int(s)] for s in scope_slots]
        corrupted_videos: Dict[str, torch.Tensor] = {}
        for v_reg in grid_visual_regimes:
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
                )

        scope_grid: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for v_reg in grid_visual_regimes:
            v_tensor = corrupted_videos[v_reg]
            eff_scope = "__clean__" if v_reg == "clean" else scope_name
            for w_reg in grid_wifi_regimes:
                if w_reg not in wifi_by_regime:
                    continue
                w_tensor = wifi_by_regime[w_reg]
                cache_key = (eff_scope, v_reg, w_reg)
                if cache_key not in head_cache:
                    # Strictly ONE frozen forward pass per head per unique cell
                    hb_heads = _extract_hb_heads(
                        hb_net, w_tensor, v_tensor, device=eval_device, batch_size=batch_size
                    )
                    hb_outs, hb_alpha_prec = _evaluate_hb_rules(
                        hb_heads,
                        visible_zone_indices=visible_zone_indices,
                        output_size=output_size,
                        log_var_min=eff_lv_min,
                        log_var_max=eff_lv_max,
                        lambda_alpha=eff_lambda,
                        alpha_min=eff_alpha_min,
                        alpha_max=eff_alpha_max,
                        equal_ridge_weight=float(equal_ridge_weight),
                        eps_alpha=float(eps_alpha),
                    )
                    all_rule_outs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = dict(hb_outs)
                    if dg_net is not None:
                        dg_heads = _extract_detgate_heads(
                            dg_net, w_tensor, v_tensor, device=eval_device, batch_size=batch_size
                        )
                        dg_outs = _evaluate_detgate_rules(
                            dg_heads,
                            hb_alpha_prec,
                            visible_zone_indices=list(dg_net.visible_zone_indices),
                            output_size=int(getattr(dg_net, "output_size", output_size)),
                            lambda_alpha=eff_lambda,
                            alpha_min=eff_alpha_min,
                            alpha_max=eff_alpha_max,
                            equal_ridge_weight=float(equal_ridge_weight),
                            eps_alpha=float(eps_alpha),
                        )
                        all_rule_outs.update(dg_outs)

                    head_cache[cache_key] = {
                        r_name: _compute_rule_metrics(
                            preds=preds_t.detach().cpu().numpy(),
                            targets=targets_np,
                            gt_total_raw=gt_total_np,
                            video_list=video_list,
                            fusion_video_scheme=fusion_video_scheme,
                            alpha_t=alpha_t.detach().cpu().numpy(),
                            alpha_min=eff_alpha_min,
                            alpha_max=eff_alpha_max,
                        )
                        for r_name, (preds_t, alpha_t) in all_rule_outs.items()
                    }
                scope_grid[f"{v_reg}__{w_reg}"] = head_cache[cache_key]
        grid_2d[scope_name] = scope_grid

    summary = _aggregate_summary(grid_2d, rules)
    return {
        "meta": base_meta,
        "summary": summary,
        "grid_2d": grid_2d,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone counterfactual 7-way (+5 DetGate) gain-swap evaluator for Route 1."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument("--wifi-file", type=str, default="des_maps_wifi_fz15_sigma2_bs1_sw60.mat")
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--img-dir", type=str, default="imgdata")
    parser.add_argument("--video-prefix", type=str, default="crop")
    parser.add_argument("--r1-wifi-dir", type=str, default=None)
    parser.add_argument("--strict-r1", action="store_true")
    parser.add_argument(
        "--split-protocol",
        choices=["legacy_swap", "contiguous_guard"],
        default="contiguous_guard",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--fusion-video-scheme", type=int, default=3)
    parser.add_argument("--video-list", type=int, nargs="+", default=[3, 5, 4, 2, 1])
    parser.add_argument("--heterobayes-ckpt", type=str, required=True, help="HB checkpoint (path or exp::path)")
    parser.add_argument("--detgate-ckpt", type=str, default=None, help="Optional DetGate checkpoint (path or exp::path)")
    parser.add_argument("--override", "-o", action="append", default=[], help="Extra Hydra override (repeatable)")
    parser.add_argument("--lambda-alpha", type=float, default=None, help="Optional override (default: HB ckpt value)")
    parser.add_argument("--alpha-min", type=float, default=None, help="Optional override (default: HB ckpt value)")
    parser.add_argument("--alpha-max", type=float, default=None, help="Optional override (default: HB ckpt value)")
    parser.add_argument("--equal-ridge-weight", type=float, default=0.25)
    parser.add_argument("--eps-alpha", type=float, default=1.0)
    parser.add_argument("--norm-mode", type=str, default=DEFAULT_VIDEO_NORM_MODE)
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args()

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
    if args.split_protocol == "legacy_swap":
        if args.split == "val":
            raise ValueError("legacy_swap has no separate val split.")
        split_idx = testidx
        min_guard_gap_sec = compute_min_guard_gap_sec(split_idx.tolist(), trainidx.tolist())
    else:
        tr_idx, va_idx, te_idx = get_protocol_b_splits()
        split_idx = va_idx if args.split == "val" else te_idx
        other_idx = (
            np.concatenate([tr_idx, te_idx])
            if args.split == "val"
            else np.concatenate([tr_idx, va_idx])
        )
        min_guard_gap_sec = compute_min_guard_gap_sec(split_idx.tolist(), other_idx.tolist())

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

    wifi_clean_all = load_wifi_array(os.path.join(data_dir, args.wifi_file))
    wifi_by_regime: Dict[str, torch.Tensor] = {
        "wifi_clean_14ap": torch.from_numpy(np.ascontiguousarray(wifi_clean_all[split_idx])).float()
    }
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
            elif args.strict_r1:
                raise FileNotFoundError(f"Missing required R1 WiFi file: {fpath}")

    ckpt_sha256: Dict[str, str] = {}
    net_config_source: Dict[str, str] = {}
    effective_net_config: Dict[str, Dict[str, Any]] = {}
    hb_exp, hb_model, hb_dm_hp, hb_cfg_proto, hb_path, hb_cfg_info = _load_model_spec_with_meta(
        args.heterobayes_ckpt,
        default_experiment="proto_b_r1_hetero_bayes",
        extra_overrides=args.override,
        project_root=project_root,
    )
    validate_checkpoint_eval_contract(
        model_name="HeteroBayes",
        model=hb_model,
        eval_video_list=args.video_list,
        eval_fusion_video_scheme=args.fusion_video_scheme,
        eval_split_protocol=args.split_protocol,
        ckpt_dm_hparams=hb_dm_hp,
        cfg_split_protocol=hb_cfg_proto,
    )
    ckpt_sha256["HeteroBayes"] = compute_file_sha256(hb_path)
    net_config_source["HeteroBayes"] = str(hb_cfg_info["net_config_source"])
    effective_net_config["HeteroBayes"] = dict(hb_cfg_info["effective_net_config"])

    dg_model: Optional[nn.Module] = None
    if args.detgate_ckpt:
        _, dg_model, dg_dm_hp, dg_cfg_proto, dg_path, dg_cfg_info = _load_model_spec_with_meta(
            args.detgate_ckpt,
            default_experiment="proto_b_r1_det_gate",
            extra_overrides=args.override,
            project_root=project_root,
        )
        validate_checkpoint_eval_contract(
            model_name="DetGate",
            model=dg_model,
            eval_video_list=args.video_list,
            eval_fusion_video_scheme=args.fusion_video_scheme,
            eval_split_protocol=args.split_protocol,
            ckpt_dm_hparams=dg_dm_hp,
            cfg_split_protocol=dg_cfg_proto,
        )
        ckpt_sha256["DetGate"] = compute_file_sha256(dg_path)
        net_config_source["DetGate"] = str(dg_cfg_info["net_config_source"])
        effective_net_config["DetGate"] = dict(dg_cfg_info["effective_net_config"])

    report = run_gain_swap_evaluation(
        hb_model=hb_model,
        dg_model=dg_model,
        wifi_by_regime=wifi_by_regime,
        video_clean=video_clean,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=args.video_list,
        fusion_video_scheme=args.fusion_video_scheme,
        norm_mode=args.norm_mode,
        eval_seed=args.eval_seed,
        lambda_alpha=args.lambda_alpha,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        equal_ridge_weight=args.equal_ridge_weight,
        eps_alpha=args.eps_alpha,
        batch_size=args.batch_size,
        device=device,
        frame_indices=split_idx.tolist(),
        meta={
            "split_protocol": args.split_protocol,
            "split": args.split,
            "min_guard_gap_sec": min_guard_gap_sec,
            "checkpoint_sha256": ckpt_sha256,
            "net_config_source": net_config_source,
            "effective_net_config": effective_net_config,
            "heterobayes_experiment": hb_exp,
            "wifi_file": args.wifi_file,
            "r1_wifi_dir": args.r1_wifi_dir,
        },
    )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved R1 gain-swap JSON report to {out_json}")

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_markdown_report(report), encoding="utf-8")
        print(f"Saved R1 gain-swap Markdown report to {out_md}")


if __name__ == "__main__":
    main()
