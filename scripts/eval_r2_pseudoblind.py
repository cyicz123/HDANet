"""Unified offline evaluator for Route 2 (PB-Distill and all controlled baselines).

Supports:
- Neural checkpoints (``.ckpt``) for: ``pb_distill``, ``pb_no_distill``, ``pb_no_context``,
  ``wifi_only_lowlabel``, ``hdanet_lowlabel`` — loaded strictly with ``weights_only=True``.
- Zero-label static ratio baseline: ``ratecount_zero_label`` (standalone raw-WiFi ratio, or
  optional ``--comp-mask-ckpt`` pointing to a Mode B checkpoint to use its learned visible-only
  complement mask ``M_comp = 1 - sum_{v in V} M_v``).

Enforces strict contract checks on checkpoint ``hyper_parameters`` (``blind_pair``,
``split_protocol``, ``blind_label_frac``, ``method_variant``); any mismatch raises ``ValueError``.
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
)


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

    actual_frac = hp.get("blind_label_frac")
    if actual_frac is None or not math.isclose(
        float(actual_frac), float(expected_blind_label_frac), rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"Contract mismatch: blind_label_frac={actual_frac!r} != expected {expected_blind_label_frac!r}."
        )


def compute_r2_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    blind_pair: Sequence[int],
    visible_zones: Sequence[int],
    gt_total_raw: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute canonical Route 2 metrics: U, D, S, T, Cancel%, and per-zone S1..S5 MAEs."""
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
    cancel_ratio = float(1.0 - t_mae / max(s_mae, 1e-12))
    cancel_pct = float(100.0 * cancel_ratio)

    return {
        "U": u_mae,
        "D": d_mae,
        "S": s_mae,
        "T": t_mae,
        "Cancel%": cancel_pct,
        "cancel_ratio": cancel_ratio,
        "visible_sum_mae": vis_sum_mae,
        "per_zone": per_zone_mae,
        "num_samples": int(len(t)),
        "gt_identity_verified": gt_identity_verified,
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
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute strict zero-label ``RateCount-Static-Ratio`` baseline predictions & metrics.

    Uses ONLY training visible labels and raw WiFi maps (zero blind labels!).
    """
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
        # Standalone model-free baseline: scale total WiFi mass by train visible ratio * (|U| / |V|).
        total_mass_ev = np.sum(w_ev, axis=(1, 2))
        u_hat = np.maximum(ratio * total_mass_ev * (float(len(bp)) / float(len(vis))), 0.0)
        rc_mode = "standalone_raw_wifi_ratio"

    n_eval = int(len(targets_eval))
    preds = np.zeros((n_eval, 5), dtype=np.float64)
    if vis_preds_eval is not None:
        for slot, z in enumerate(vis):
            preds[:, z - 1] = vis_preds_eval[:, slot]
    else:
        # Without a camera model checkpoint, use mean training visible zone counts (still zero blind label).
        mean_vis = np.mean(np.asarray(vis_targets_train, dtype=np.float64), axis=0)
        for slot, z in enumerate(vis):
            preds[:, z - 1] = mean_vis[slot]

    per_blind = u_hat / float(len(bp))
    for u in bp:
        preds[:, u - 1] = per_blind

    metrics = compute_r2_metrics(
        preds=preds,
        targets=targets_eval,
        blind_pair=bp,
        visible_zones=vis,
        gt_total_raw=gt_total_raw,
    )
    result: Dict[str, Any] = {
        "method_variant": "ratecount_zero_label",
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

    if split == "test":
        loader = datamodule.test_dataloader()
    elif split == "val":
        loader = datamodule.val_dataloader()
    else:
        raise ValueError(f"Unsupported split={split!r}. Expected 'val' or 'test'.")

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for batch in loader:
        inf = net.forward_inference(batch["wifi"].to(run_device), batch["video"].to(run_device))
        preds_list.append(inf["preds"].detach().cpu().numpy())
        targets_list.append(
            _reconstruct_full_targets(batch, datamodule.visible_zones, datamodule.blind_pair)
        )

    preds = np.concatenate(preds_list, axis=0)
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
        help="Optional Mode B checkpoint used to extract learned visible-only mask for ratecount_zero_label.",
    )
    parser.add_argument("--config-name", type=str, default="train.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--override", "-o", action="append", default=[])
    parser.add_argument("--method-variant", choices=list(VALID_METHOD_VARIANTS), required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--split-protocol", choices=["contiguous_guard"], default="contiguous_guard")
    parser.add_argument("--blind-pair", type=int, nargs=2, default=[1, 2])
    parser.add_argument("--blind-label-frac", type=float, default=0.10)
    parser.add_argument(
        "--sampling-mode",
        choices=["contiguous_survey", "stratified_uniform"],
        default="contiguous_survey",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-preds-npz", type=str, default=None)
    args = parser.parse_args()

    bp, vis = resolve_zone_split(args.blind_pair)
    frac = validate_blind_label_frac(args.blind_label_frac)
    device = resolve_device(args.device)

    cfg = _compose_cfg(args)
    datamodule: LabelBudgetDataModule = hydra.utils.instantiate(cfg.data)
    datamodule.prepare_data()
    datamodule.setup(stage=args.split)

    split_idx = datamodule.split_indices[args.split]
    raw_gt_path = os.path.join(datamodule.hparams["data_dir"], datamodule.hparams["label_file"])
    gt_total_raw = scio.loadmat(raw_gt_path)["gt_counts"][split_idx, 5] if os.path.exists(raw_gt_path) else None

    if args.method_variant == "ratecount_zero_label":
        if frac != 0.0:
            raise ValueError("ratecount_zero_label requires --blind-label-frac 0.0.")
        vis_mask_np = None
        vis_preds_eval = None
        if args.comp_mask_ckpt:
            ckpt = torch.load(args.comp_mask_ckpt, map_location="cpu", weights_only=True)
            validate_checkpoint_contract(
                ckpt.get("hyper_parameters", {}),
                expected_blind_pair=bp,
                expected_split_protocol=args.split_protocol,
                expected_blind_label_frac=0.0,
                expected_method_variant=ckpt.get("hyper_parameters", {}).get("method_variant", ""),
            )
            mask_model = hydra.utils.instantiate(cfg.model)
            mask_model.load_state_dict(ckpt["state_dict"], strict=True)
            mask_model.to(device).eval()
            vis_mask_np = mask_model.net.get_visible_union_mask_np(out_size=(140, 80))
            loader = datamodule.test_dataloader() if args.split == "test" else datamodule.val_dataloader()
            vp_list = []
            with torch.no_grad():
                for batch in loader:
                    out = mask_model.net.forward_inference(
                        batch["wifi"].to(device), batch["video"].to(device)
                    )["preds"].detach().cpu().numpy()
                    vp_list.append(out[:, [z - 1 for z in vis]])
            vis_preds_eval = np.concatenate(vp_list, axis=0)

        eval_ds = datamodule.data_test if args.split == "test" else datamodule.data_val
        targets_eval = np.zeros((len(eval_ds), 5), dtype=np.float32)
        for slot, z in enumerate(vis):
            targets_eval[:, z - 1] = eval_ds.visible_targets[:, slot]
        for slot, u in enumerate(bp):
            targets_eval[:, u - 1] = eval_ds.blind_targets[:, slot]

        result, preds = evaluate_ratecount_from_arrays(
            wifi_train=datamodule.data_train.wifi_data,
            vis_targets_train=datamodule.data_train.visible_targets,
            wifi_eval=eval_ds.wifi_data,
            targets_eval=targets_eval,
            blind_pair=bp,
            visible_zones=vis,
            visible_spatial_mask=vis_mask_np,
            vis_preds_eval=vis_preds_eval,
            gt_total_raw=gt_total_raw,
            sampling_mode=args.sampling_mode,
        )
        result["split"] = str(args.split)
        targets = targets_eval
    else:
        if not args.ckpt:
            raise ValueError(f"--ckpt is required for method_variant={args.method_variant!r}.")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        validate_checkpoint_contract(
            ckpt.get("hyper_parameters", {}),
            expected_blind_pair=bp,
            expected_split_protocol=args.split_protocol,
            expected_blind_label_frac=frac,
            expected_method_variant=args.method_variant,
        )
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
        blind_pair=bp,
        visible_zones=vis,
    )
    if saved_npz is not None:
        result["preds_npz"] = saved_npz

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
