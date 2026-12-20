"""Unified offline evaluator for Route 2 (PB-Distill and all controlled baselines).

Key guarantees:
1. Single-source-of-truth three-way contract validation BEFORE any data or weight I/O:
   ``explicit CLI args == resolved Hydra cfg (data & model) == checkpoint hyper_parameters``
   covering ``blind_pair``, ordered ``visible_zones``, ``split_protocol``, ``blind_label_frac``,
   and ``method_variant``.
2. Low-label ``--split val`` runs strict visible-only + pseudo-blind validation mode
   (``eval_scope="val_visible_only_zero_leakage"``): never reads outer val blind labels, never
   runs full-scene GT identity check against zeroed placeholders, and sets blind-dependent metrics
   (``U``, ``D``, ``S``, ``T``, ``Cancel%``, ``scene_cancel_pct``, blind per-zone MAEs) to ``None``.
3. Pair-aware ``Cancel% = 100 * (D - U) / D`` shared with ``PseudoBlindLitModule`` (plus separate
   ``scene_cancel_pct = 100 * (S - T) / S``).
4. ``ratecount_zero_label`` strictly requires ``--comp-mask-ckpt`` (matching Mode B checkpoint)
   or ``--visible-mask-path`` (``.npy`` / ``.pt``). The unmasked full-map ``|U|/|V|`` heuristic
   is exposed separately as ``ratecount_uniform_approx``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import hydra
import numpy as np
import rootutils
import scipy.io as scio
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.label_budget_datamodule import (
    LabelBudgetDataModule,
    compute_visible_static_ratio,
    resolve_zone_split,
    to_native,
    validate_blind_label_frac,
)
from src.models.components.pseudoblind_distill import (
    VALID_METHOD_VARIANTS,
    assert_no_leaked_wifi_checkpoint,
    compute_pair_cancel_metrics,
)

MASK_CAPABLE_VARIANTS: Tuple[str, ...] = ("pb_distill", "pb_no_distill", "pb_no_context")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def validate_checkpoint_contract(
    ckpt_hparams: Dict[str, Any],
    expected_blind_pair: Sequence[int],
    expected_split_protocol: str,
    expected_blind_label_frac: float,
    expected_method_variant: str,
    expected_visible_zones: Optional[Sequence[int]] = None,
) -> None:
    """Strictly verify checkpoint contract metadata; raise ``ValueError`` on any mismatch."""
    hp = to_native(ckpt_hparams) if ckpt_hparams else {}
    if not isinstance(hp, dict):
        raise ValueError(f"Checkpoint hyper_parameters must be a dict, got {type(hp).__name__}.")

    actual_proto = hp.get("split_protocol")
    if actual_proto != expected_split_protocol:
        raise ValueError(
            f"Contract mismatch: split_protocol={actual_proto!r} != expected {expected_split_protocol!r}."
        )

    actual_variant = hp.get("method_variant")
    if actual_variant != expected_method_variant:
        raise ValueError(
            f"Contract mismatch: method_variant={actual_variant!r} != expected {expected_method_variant!r}."
        )

    actual_bp = hp.get("blind_pair")
    if actual_bp is None or [int(x) for x in actual_bp] != [int(x) for x in expected_blind_pair]:
        raise ValueError(
            f"Contract mismatch: blind_pair={actual_bp!r} != expected {list(expected_blind_pair)!r}."
        )

    if expected_visible_zones is not None:
        actual_vis = hp.get("visible_zones")
        if actual_vis is None or [int(x) for x in actual_vis] != [int(x) for x in expected_visible_zones]:
            raise ValueError(
                f"Contract mismatch: visible_zones={actual_vis!r} != expected {list(expected_visible_zones)!r}."
            )

    actual_frac = hp.get("blind_label_frac")
    if actual_frac is None or not math.isclose(
        float(actual_frac), float(expected_blind_label_frac), rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"Contract mismatch: blind_label_frac={actual_frac!r} != expected {expected_blind_label_frac!r}."
        )


def resolve_and_validate_hydra_contract(
    cfg: Any,
    cli_method_variant: str,
    cli_blind_pair: Optional[Sequence[int]] = None,
    cli_visible_zones: Optional[Sequence[int]] = None,
    cli_blind_label_frac: Optional[float] = None,
    cli_sampling_mode: Optional[str] = None,
    cli_split_protocol: Optional[str] = None,
    require_comp_mask_model: bool = False,
) -> Dict[str, Any]:
    """Enforce single-source-of-truth contract across resolved Hydra ``cfg`` and explicit CLI flags."""
    data_cfg = to_native(cfg.data)
    model_cfg = to_native(cfg.model) if getattr(cfg, "model", None) is not None else {}

    cfg_bp, cfg_vis = resolve_zone_split(
        data_cfg["blind_pair"],
        data_cfg.get("visible_zones"),
    )
    cfg_proto = str(data_cfg["split_protocol"])
    cfg_frac = validate_blind_label_frac(data_cfg["blind_label_frac"])
    cfg_mode = str(data_cfg["sampling_mode"])

    # Cross-check cfg.model and cfg.model.net against cfg.data for neural variants
    # AND for ratecount_zero_label when --comp-mask-ckpt is supplied.
    is_ratecount = cli_method_variant in ("ratecount_zero_label", "ratecount_uniform_approx")
    check_model = (not is_ratecount) or bool(require_comp_mask_model)
    if check_model and model_cfg:
        m_bp, m_vis = resolve_zone_split(
            model_cfg.get("blind_pair", cfg_bp),
            model_cfg.get("visible_zones", cfg_vis),
        )
        if m_bp != cfg_bp:
            raise ValueError(
                f"Hydra contract mismatch: cfg.data.blind_pair={cfg_bp} != cfg.model.blind_pair={m_bp}."
            )
        if m_vis != cfg_vis:
            raise ValueError(
                f"Hydra contract mismatch: cfg.data.visible_zones={cfg_vis} != cfg.model.visible_zones={m_vis}."
            )
        if "split_protocol" in model_cfg and str(model_cfg["split_protocol"]) != cfg_proto:
            raise ValueError(
                f"Hydra contract mismatch: cfg.data.split_protocol={cfg_proto!r} != "
                f"cfg.model.split_protocol={model_cfg['split_protocol']!r}."
            )
        if "blind_label_frac" in model_cfg and not math.isclose(
            float(model_cfg["blind_label_frac"]), cfg_frac, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                f"Hydra contract mismatch: cfg.data.blind_label_frac={cfg_frac} != "
                f"cfg.model.blind_label_frac={model_cfg['blind_label_frac']}."
            )
        if is_ratecount:
            mask_cfg_variant = str(model_cfg.get("method_variant", ""))
            if mask_cfg_variant not in MASK_CAPABLE_VARIANTS:
                raise ValueError(
                    f"Hydra contract mismatch: cfg.model.method_variant={mask_cfg_variant!r} "
                    f"cannot supply a visible spatial mask; expected one of {MASK_CAPABLE_VARIANTS}."
                )
        elif "method_variant" in model_cfg and str(model_cfg["method_variant"]) != cli_method_variant:
            raise ValueError(
                f"CLI/Hydra contract mismatch: --method-variant={cli_method_variant!r} != "
                f"cfg.model.method_variant={model_cfg['method_variant']!r}."
            )

        # Also validate cfg.model.net directly so `-o model.net.visible_zones=[...]` cannot slip through!
        net_cfg = model_cfg.get("net")
        if isinstance(net_cfg, dict):
            n_bp, n_vis = resolve_zone_split(
                net_cfg.get("blind_pair", cfg_bp),
                net_cfg.get("visible_zones", cfg_vis),
            )
            if n_bp != cfg_bp:
                raise ValueError(
                    f"Hydra contract mismatch: cfg.data.blind_pair={cfg_bp} != cfg.model.net.blind_pair={n_bp}."
                )
            if n_vis != cfg_vis:
                raise ValueError(
                    f"Hydra contract mismatch: cfg.data.visible_zones={cfg_vis} != cfg.model.net.visible_zones={n_vis}."
                )
            if "blind_label_frac" in net_cfg and not math.isclose(
                float(net_cfg["blind_label_frac"]), cfg_frac, rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Hydra contract mismatch: cfg.data.blind_label_frac={cfg_frac} != "
                    f"cfg.model.net.blind_label_frac={net_cfg['blind_label_frac']}."
                )
            if "method_variant" in net_cfg:
                net_variant = str(net_cfg["method_variant"])
                expected_v = str(model_cfg.get("method_variant", cli_method_variant)) if is_ratecount else cli_method_variant
                if net_variant != expected_v:
                    raise ValueError(
                        f"Hydra contract mismatch: cfg.model.net.method_variant={net_variant!r} != "
                        f"expected {expected_v!r}."
                    )

    # Validate every explicitly passed CLI flag against resolved Hydra config.
    if cli_blind_pair is not None:
        cli_bp_norm = sorted(int(z) for z in cli_blind_pair)
        if cli_bp_norm != cfg_bp:
            raise ValueError(
                f"CLI/Hydra contract mismatch: --blind-pair={cli_bp_norm} != cfg.data.blind_pair={cfg_bp}."
            )
    if cli_visible_zones is not None:
        cli_vis_norm = [int(z) for z in cli_visible_zones]
        if cli_vis_norm != cfg_vis:
            raise ValueError(
                f"CLI/Hydra contract mismatch: --visible-zones={cli_vis_norm} != "
                f"resolved cfg.data.visible_zones={cfg_vis}."
            )
    if cli_blind_label_frac is not None:
        cli_frac_norm = validate_blind_label_frac(cli_blind_label_frac)
        if not math.isclose(cli_frac_norm, cfg_frac, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"CLI/Hydra contract mismatch: --blind-label-frac={cli_frac_norm} != "
                f"cfg.data.blind_label_frac={cfg_frac}."
            )
    if cli_sampling_mode is not None and str(cli_sampling_mode) != cfg_mode:
        raise ValueError(
            f"CLI/Hydra contract mismatch: --sampling-mode={cli_sampling_mode!r} != "
            f"cfg.data.sampling_mode={cfg_mode!r}."
        )
    if cli_split_protocol is not None and str(cli_split_protocol) != cfg_proto:
        raise ValueError(
            f"CLI/Hydra contract mismatch: --split-protocol={cli_split_protocol!r} != "
            f"cfg.data.split_protocol={cfg_proto!r}."
        )

    return {
        "method_variant": str(cli_method_variant),
        "blind_pair": cfg_bp,
        "visible_zones": cfg_vis,
        "split_protocol": cfg_proto,
        "blind_label_frac": cfg_frac,
        "sampling_mode": cfg_mode,
    }


def compute_r2_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    blind_pair: Sequence[int],
    visible_zones: Sequence[int],
    gt_total_raw: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute canonical Route 2 full 5-zone metrics with pair-aware ``Cancel%``."""
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 2 or p.shape[1] != 5:
        raise ValueError(f"Expected (N, 5) arrays for preds/targets, got {p.shape} and {t.shape}.")

    gt_identity_verified = True
    if gt_total_raw is not None:
        gt_raw = np.asarray(gt_total_raw, dtype=np.float64)
        if not np.allclose(t.sum(axis=1), gt_raw, atol=1e-4):
            raise AssertionError("GT identity violated: sum(S1..S5) != gt_counts[:, 5].")
    else:
        gt_identity_verified = False

    per_zone_mae = {f"S{i + 1}": float(np.mean(np.abs(p[:, i] - t[:, i]))) for i in range(5)}
    blind_idx = [int(z) - 1 for z in blind_pair]
    vis_idx = [int(z) - 1 for z in visible_zones]

    u_mae = float(np.mean(np.abs(p[:, blind_idx].sum(axis=1) - t[:, blind_idx].sum(axis=1))))
    d_mae = float(sum(per_zone_mae[f"S{i + 1}"] for i in blind_idx))
    s_mae = float(sum(per_zone_mae.values()))
    t_mae = float(np.mean(np.abs(p.sum(axis=1) - t.sum(axis=1))))
    vis_sum_mae = float(np.mean(np.abs(p[:, vis_idx].sum(axis=1) - t[:, vis_idx].sum(axis=1))))
    cancel = compute_pair_cancel_metrics(u_mae=u_mae, d_mae=d_mae, s_mae=s_mae, t_mae=t_mae)

    return {
        "eval_scope": "full_5zone_eval",
        "U": u_mae,
        "D": d_mae,
        "S": s_mae,
        "T": t_mae,
        "Cancel%": cancel["cancel_pct"],
        "cancel_ratio": cancel["cancel_ratio"],
        "scene_cancel_pct": cancel["scene_cancel_pct"],
        "scene_cancel_ratio": cancel["scene_cancel_ratio"],
        "visible_sum_mae": vis_sum_mae,
        "visible_zone_mae": {f"S{int(z)}": per_zone_mae[f"S{int(z)}"] for z in visible_zones},
        "per_zone": per_zone_mae,
        "num_samples": int(len(t)),
        "gt_identity_verified": gt_identity_verified,
    }


def compute_val_visible_only_metrics(
    preds: np.ndarray,
    visible_targets: np.ndarray,
    visible_zones: Sequence[int],
) -> Dict[str, Any]:
    """Compute zero-leakage visible-only metrics for low-label ``--split val``."""
    p = np.asarray(preds, dtype=np.float64)
    vt = np.asarray(visible_targets, dtype=np.float64)
    vis_idx = [int(z) - 1 for z in visible_zones]
    vis_preds = p[:, vis_idx]
    if vis_preds.shape != vt.shape:
        raise ValueError(
            f"Visible preds/targets shape mismatch: {vis_preds.shape} vs {vt.shape}."
        )
    vis_zone_mae = {
        f"S{int(z)}": float(np.mean(np.abs(vis_preds[:, slot] - vt[:, slot])))
        for slot, z in enumerate(visible_zones)
    }
    vis_sum_mae = float(np.mean(np.abs(vis_preds.sum(axis=1) - vt.sum(axis=1))))
    per_zone: Dict[str, Optional[float]] = {f"S{i + 1}": None for i in range(5)}
    for z_key, val in vis_zone_mae.items():
        per_zone[z_key] = val

    return {
        "eval_scope": "val_visible_only_zero_leakage",
        "U": None,
        "D": None,
        "S": None,
        "T": None,
        "Cancel%": None,
        "cancel_ratio": None,
        "scene_cancel_pct": None,
        "scene_cancel_ratio": None,
        "visible_sum_mae": vis_sum_mae,
        "visible_zone_mae": vis_zone_mae,
        "per_zone": per_zone,
        "num_samples": int(len(vt)),
        "gt_identity_verified": False,
    }


def _reconstruct_full_targets(
    batch: Dict[str, torch.Tensor],
    visible_zones: Sequence[int],
    blind_pair: Sequence[int],
) -> np.ndarray:
    vis_t = batch["visible_targets"].detach().cpu().numpy()
    blind_t = batch["blind_targets"].detach().cpu().numpy()
    targets = np.zeros((vis_t.shape[0], 5), dtype=np.float32)
    for slot, z in enumerate(visible_zones):
        targets[:, z - 1] = vis_t[:, slot]
    for slot, u in enumerate(blind_pair):
        targets[:, u - 1] = blind_t[:, slot]
    return targets


def _load_visible_mask_file(mask_path: str, target_hw: Tuple[int, int]) -> np.ndarray:
    """Load an explicit 2D visible spatial mask from ``.npy`` or ``.pt`` and resize to ``target_hw``."""
    p = Path(mask_path)
    if not p.exists():
        raise FileNotFoundError(f"Visible spatial mask file not found: {mask_path}")
    if p.suffix == ".npy":
        arr = np.load(p).astype(np.float32)
    elif p.suffix in (".pt", ".pth"):
        loaded = torch.load(p, map_location="cpu", weights_only=True)
        arr = loaded.detach().cpu().numpy().astype(np.float32) if isinstance(loaded, torch.Tensor) else np.asarray(loaded, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported visible mask format {p.suffix!r}. Expected .npy, .pt, or .pth.")
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D visible spatial mask, got shape {arr.shape}.")
    if arr.shape != tuple(target_hw):
        t = torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
        arr = t.squeeze(0).squeeze(0).numpy()
    return np.clip(arr, 0.0, 1.0)


def _save_preds_npz(
    npz_path: Optional[str],
    preds: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    blind_pair: Sequence[int],
    visible_zones: Sequence[int],
) -> Optional[str]:
    if not npz_path:
        return None
    out_path = Path(npz_path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_name(out_path.name + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        preds=np.asarray(preds, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        indices=np.asarray(indices, dtype=np.int64),
        blind_pair=np.asarray(list(blind_pair), dtype=np.int64),
        visible_zones=np.asarray(list(visible_zones), dtype=np.int64),
    )
    return str(out_path)


def evaluate_ratecount_from_arrays(
    wifi_train: np.ndarray,
    vis_targets_train: np.ndarray,
    wifi_eval: np.ndarray,
    targets_eval: np.ndarray,
    blind_pair: Sequence[int],
    visible_zones: Sequence[int],
    visible_spatial_mask: Optional[np.ndarray] = None,
    vis_preds_eval: Optional[np.ndarray] = None,
    gt_total_raw: Optional[np.ndarray] = None,
    sampling_mode: str = "contiguous_survey",
    pseudo_blind_val_mae: Optional[float] = None,
    method_variant: str = "ratecount_zero_label",
    visible_only_val: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute strict zero-label ``RateCount-Static-Ratio`` (or explicit ``ratecount_uniform_approx``).

    Standard ``ratecount_zero_label`` REQUIRES ``visible_spatial_mask`` so it strictly computes
    ``(sum(y_vis_train) / sum(W_vis_train)) * W_comp``.
    """
    if method_variant not in ("ratecount_zero_label", "ratecount_uniform_approx"):
        raise ValueError(
            f"Unsupported ratecount method_variant={method_variant!r}."
        )
    if method_variant == "ratecount_zero_label" and visible_spatial_mask is None:
        raise ValueError(
            "ratecount_zero_label requires a visible spatial mask via --comp-mask-ckpt "
            "(matching Mode B checkpoint) or --visible-mask-path. Use "
            "method_variant='ratecount_uniform_approx' explicitly for the unmasked |U|/|V| heuristic."
        )

    bp, vis = resolve_zone_split(blind_pair, visible_zones)
    w_tr = np.asarray(wifi_train, dtype=np.float64)
    w_ev = np.asarray(wifi_eval, dtype=np.float64)
    if w_tr.ndim == 4:
        w_tr = w_tr[:, 0]
    if w_ev.ndim == 4:
        w_ev = w_ev[:, 0]

    ratio_stats = compute_visible_static_ratio(
        wifi_train=w_tr,
        visible_targets_train=vis_targets_train,
        visible_spatial_mask=visible_spatial_mask,
    )
    ratio = ratio_stats["ratio"]

    if visible_spatial_mask is not None:
        m_vis = np.asarray(visible_spatial_mask, dtype=np.float64)
        m_comp = np.clip(1.0 - m_vis, 0.0, 1.0)
        comp_mass_ev = np.sum(w_ev * m_comp[None, :, :], axis=(1, 2))
        u_hat = np.maximum(ratio * comp_mass_ev, 0.0)
        rc_mode = "visible_mask_ratio"
    else:
        total_mass_ev = np.sum(w_ev, axis=(1, 2))
        u_hat = np.maximum(ratio * total_mass_ev * (float(len(bp)) / float(len(vis))), 0.0)
        rc_mode = "uniform_approx_raw_wifi_ratio"

    n_eval = int(len(targets_eval))
    preds = np.zeros((n_eval, 5), dtype=np.float64)
    if vis_preds_eval is not None:
        for slot, z in enumerate(vis):
            preds[:, z - 1] = vis_preds_eval[:, slot]
    else:
        mean_vis = np.mean(np.asarray(vis_targets_train, dtype=np.float64), axis=0)
        for slot, z in enumerate(vis):
            preds[:, z - 1] = mean_vis[slot]

    per_blind = u_hat / float(len(bp))
    for u in bp:
        preds[:, u - 1] = per_blind

    if visible_only_val:
        vis_targets_eval = targets_eval[:, [z - 1 for z in vis]]
        metrics = compute_val_visible_only_metrics(
            preds=preds,
            visible_targets=vis_targets_eval,
            visible_zones=vis,
        )
    else:
        metrics = compute_r2_metrics(
            preds=preds,
            targets=targets_eval,
            blind_pair=bp,
            visible_zones=vis,
            gt_total_raw=gt_total_raw,
        )

    result: Dict[str, Any] = {
        "method_variant": str(method_variant),
        "ratecount_mode": rc_mode,
        "split_protocol": "contiguous_guard",
        "blind_pair": bp,
        "visible_zones": vis,
        "blind_label_frac": 0.0,
        "sampling_mode": str(sampling_mode),
        "mode_b_total_blind_only": True,
        "static_ratio": ratio_stats,
        "pseudo_blind_val_mae": pseudo_blind_val_mae,
        "zero_leakage_verified": True,
        **metrics,
    }
    return result, preds


@torch.no_grad()
def evaluate_module_on_datamodule(
    model: torch.nn.Module,
    datamodule: LabelBudgetDataModule,
    split: str = "test",
    device: Optional[torch.device] = None,
    gt_total_raw: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a ``PseudoBlindLitModule`` on a ``LabelBudgetDataModule``."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split={split!r}. Expected 'val' or 'test'.")

    run_device = device if device is not None else torch.device("cpu")
    model = model.to(run_device)
    model.eval()
    net = model.net if hasattr(model, "net") else model

    datamodule.prepare_data()
    datamodule.setup(stage=split)

    val_loader = datamodule.val_dataloader()
    val_errs: List[float] = []
    val_weights: List[int] = []
    for batch in val_loader:
        err = net.compute_val_pseudo_blind_mae(
            wifi=batch["wifi"].to(run_device),
            video=batch["video"].to(run_device),
            visible_targets=batch["visible_targets"].to(run_device),
        )
        bsz = int(batch["wifi"].shape[0])
        val_errs.append(float(err.item()) * bsz)
        val_weights.append(bsz)
    pseudo_blind_val_mae = (
        float(sum(val_errs) / max(sum(val_weights), 1)) if val_weights else None
    )

    visible_only_val = (split == "val") and (float(datamodule.blind_label_frac) < 1.0)
    loader = datamodule.test_dataloader() if split == "test" else datamodule.val_dataloader()

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    vis_targets_list: List[np.ndarray] = []
    for batch in loader:
        inf = net.forward_inference(batch["wifi"].to(run_device), batch["video"].to(run_device))
        preds_list.append(inf["preds"].detach().cpu().numpy())
        vis_targets_list.append(batch["visible_targets"].detach().cpu().numpy())
        if not visible_only_val:
            targets_list.append(
                _reconstruct_full_targets(batch, datamodule.visible_zones, datamodule.blind_pair)
            )

    preds = np.concatenate(preds_list, axis=0)
    if visible_only_val:
        vis_targets = np.concatenate(vis_targets_list, axis=0)
        targets = vis_targets
        metrics = compute_val_visible_only_metrics(
            preds=preds,
            visible_targets=vis_targets,
            visible_zones=datamodule.visible_zones,
        )
    else:
        targets = np.concatenate(targets_list, axis=0)
        metrics = compute_r2_metrics(
            preds=preds,
            targets=targets,
            blind_pair=datamodule.blind_pair,
            visible_zones=datamodule.visible_zones,
            gt_total_raw=gt_total_raw,
        )

    result: Dict[str, Any] = {
        "method_variant": str(model.method_variant),
        "split_protocol": str(datamodule.hparams["split_protocol"]),
        "split": str(split),
        "blind_pair": list(datamodule.blind_pair),
        "visible_zones": list(datamodule.visible_zones),
        "blind_label_frac": float(datamodule.blind_label_frac),
        "sampling_mode": str(datamodule.sampling_mode),
        "mode_b_total_blind_only": bool(datamodule.blind_label_frac == 0.0),
        "pseudo_blind_val_mae": pseudo_blind_val_mae,
        "zero_leakage_verified": True,
        **metrics,
    }
    return result, preds, targets


def _compose_cfg(args: argparse.Namespace) -> Any:
    project_root = rootutils.find_root(indicator=".project-root")
    config_dir = str(project_root / "configs")
    overrides = list(args.override or [])
    if args.experiment:
        overrides = [f"experiment={args.experiment}"] + overrides
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name=args.config_name, overrides=overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(project_root)
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified offline evaluator for HDANet Route 2.")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to Lightning checkpoint (.ckpt).")
    parser.add_argument(
        "--comp-mask-ckpt",
        type=str,
        default=None,
        help="Mode B checkpoint used to extract learned visible-only mask for ratecount_zero_label.",
    )
    parser.add_argument(
        "--visible-mask-path",
        type=str,
        default=None,
        help="Explicit 2D visible spatial mask (.npy/.pt/.pth) for ratecount_zero_label.",
    )
    parser.add_argument("--config-name", type=str, default="train.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--override", "-o", action="append", default=[])
    parser.add_argument("--method-variant", choices=list(VALID_METHOD_VARIANTS), required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--split-protocol", choices=["contiguous_guard"], default=None)
    parser.add_argument("--blind-pair", type=int, nargs=2, default=None)
    parser.add_argument("--visible-zones", type=int, nargs=3, default=None)
    parser.add_argument("--blind-label-frac", type=float, default=None)
    parser.add_argument(
        "--sampling-mode",
        choices=["contiguous_survey", "stratified_uniform"],
        default=None,
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-preds-npz", type=str, default=None)
    args = parser.parse_args()

    # 1. Compose Hydra config and validate CLI == Hydra (single source of truth) BEFORE any I/O!
    cfg = _compose_cfg(args)
    contract = resolve_and_validate_hydra_contract(
        cfg=cfg,
        cli_method_variant=args.method_variant,
        cli_blind_pair=args.blind_pair,
        cli_visible_zones=args.visible_zones,
        cli_blind_label_frac=args.blind_label_frac,
        cli_sampling_mode=args.sampling_mode,
        cli_split_protocol=args.split_protocol,
        require_comp_mask_model=bool(args.comp_mask_ckpt),
    )
    bp = contract["blind_pair"]
    vis = contract["visible_zones"]
    frac = contract["blind_label_frac"]
    proto = contract["split_protocol"]
    sampling_mode = contract["sampling_mode"]
    device = resolve_device(args.device)

    is_ratecount = args.method_variant in ("ratecount_zero_label", "ratecount_uniform_approx")
    if is_ratecount:
        if frac != 0.0:
            raise ValueError(f"{args.method_variant} requires blind_label_frac == 0.0, got {frac}.")
        if args.method_variant == "ratecount_zero_label" and not (
            args.comp_mask_ckpt or args.visible_mask_path
        ):
            raise ValueError(
                "ratecount_zero_label requires --comp-mask-ckpt or --visible-mask-path."
            )
    else:
        if not args.ckpt:
            raise ValueError(f"--ckpt is required for method_variant={args.method_variant!r}.")

    # 2. Validate checkpoint contract BEFORE instantiating/loading weights or reading dataset arrays!
    ckpt: Optional[Dict[str, Any]] = None
    if is_ratecount and args.comp_mask_ckpt:
        ckpt = torch.load(args.comp_mask_ckpt, map_location="cpu", weights_only=True)
        mask_hp = to_native(ckpt.get("hyper_parameters", {}))
        mask_variant = str(mask_hp.get("method_variant", ""))
        if mask_variant not in MASK_CAPABLE_VARIANTS:
            raise ValueError(
                f"--comp-mask-ckpt variant {mask_variant!r} does not expose a visible spatial mask. "
                f"Expected one of {MASK_CAPABLE_VARIANTS}."
            )
        validate_checkpoint_contract(
            mask_hp,
            expected_blind_pair=bp,
            expected_visible_zones=vis,
            expected_split_protocol=proto,
            expected_blind_label_frac=0.0,
            expected_method_variant=str(to_native(cfg.model).get("method_variant", mask_variant)),
        )
    elif not is_ratecount:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        validate_checkpoint_contract(
            ckpt.get("hyper_parameters", {}),
            expected_blind_pair=bp,
            expected_visible_zones=vis,
            expected_split_protocol=proto,
            expected_blind_label_frac=frac,
            expected_method_variant=args.method_variant,
        )

    # 3. Now safely instantiate DataModule and load split arrays.
    datamodule: LabelBudgetDataModule = hydra.utils.instantiate(cfg.data)
    datamodule.prepare_data()
    datamodule.setup(stage=args.split)

    split_idx = datamodule.split_indices[args.split]
    visible_only_val = (args.split == "val") and (frac < 1.0)
    gt_total_raw = None
    if not visible_only_val:
        raw_gt_path = os.path.join(datamodule.hparams["data_dir"], datamodule.hparams["label_file"])
        if os.path.exists(raw_gt_path):
            gt_total_raw = scio.loadmat(raw_gt_path)["gt_counts"][split_idx, 5]

    if is_ratecount:
        vis_mask_np = None
        vis_preds_eval = None
        if args.comp_mask_ckpt and ckpt is not None:
            mask_model = hydra.utils.instantiate(cfg.model)
            if not hasattr(mask_model.net, "get_visible_union_mask_np"):
                raise ValueError(
                    f"Model {mask_model.net.__class__.__name__} does not implement get_visible_union_mask_np()."
                )
            mask_model.load_state_dict(ckpt["state_dict"], strict=True)
            mask_model.to(device).eval()
            h_w, w_w = datamodule.data_train.wifi_data.shape[-2:]
            vis_mask_np = mask_model.net.get_visible_union_mask_np(out_size=(h_w, w_w))
            loader = datamodule.test_dataloader() if args.split == "test" else datamodule.val_dataloader()
            vp_list = []
            with torch.no_grad():
                for batch in loader:
                    out = mask_model.net.forward_inference(
                        batch["wifi"].to(device), batch["video"].to(device)
                    )["preds"].detach().cpu().numpy()
                    vp_list.append(out[:, [z - 1 for z in datamodule.visible_zones]])
            vis_preds_eval = np.concatenate(vp_list, axis=0)
        elif args.visible_mask_path:
            h_w, w_w = datamodule.data_train.wifi_data.shape[-2:]
            vis_mask_np = _load_visible_mask_file(args.visible_mask_path, target_hw=(h_w, w_w))

        eval_ds = datamodule.data_test if args.split == "test" else datamodule.data_val
        targets_eval = np.zeros((len(eval_ds), 5), dtype=np.float32)
        for slot, z in enumerate(datamodule.visible_zones):
            targets_eval[:, z - 1] = eval_ds.visible_targets[:, slot]
        if not visible_only_val:
            for slot, u in enumerate(datamodule.blind_pair):
                targets_eval[:, u - 1] = eval_ds.blind_targets[:, slot]

        result, preds = evaluate_ratecount_from_arrays(
            wifi_train=datamodule.data_train.wifi_data,
            vis_targets_train=datamodule.data_train.visible_targets,
            wifi_eval=eval_ds.wifi_data,
            targets_eval=targets_eval,
            blind_pair=datamodule.blind_pair,
            visible_zones=datamodule.visible_zones,
            visible_spatial_mask=vis_mask_np,
            vis_preds_eval=vis_preds_eval,
            gt_total_raw=gt_total_raw,
            sampling_mode=sampling_mode,
            method_variant=args.method_variant,
            visible_only_val=visible_only_val,
        )
        result["split"] = str(args.split)
        targets = targets_eval
    else:
        assert ckpt is not None
        model = hydra.utils.instantiate(cfg.model)
        assert_no_leaked_wifi_checkpoint(
            getattr(model.net, "_wifi_pretrained_path", None),
            frac,
            getattr(model.net, "_wifi_pretrained_scope", None),
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        result, preds, targets = evaluate_module_on_datamodule(
            model=model,
            datamodule=datamodule,
            split=args.split,
            device=device,
            gt_total_raw=gt_total_raw,
        )
        result["ckpt_path"] = str(args.ckpt)

    saved_npz = _save_preds_npz(
        npz_path=args.save_preds_npz,
        preds=preds,
        targets=targets,
        indices=split_idx,
        blind_pair=datamodule.blind_pair,
        visible_zones=datamodule.visible_zones,
    )
    if saved_npz is not None:
        result["preds_npz"] = saved_npz

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
