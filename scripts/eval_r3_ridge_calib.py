import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import hydra
import numpy as np
import rootutils
import scipy.io as scio
import scipy.stats as scistats
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.causal_calib_datamodule import (
    CausalCalibDataModule,
    resolve_device,
    to_native_python,
)
from src.utils import validate_datamodule_model_contract


def _finite_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def compute_r3_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    seen_indices: Sequence[int],
    unseen_indices: Sequence[int],
    alpha_t: np.ndarray,
    zone_masses: np.ndarray,
    wifi_frames: np.ndarray,
    use_spillover_sink: bool,
) -> Dict[str, Any]:
    """Compute canonical Route 3 zone/total/U/D/Cancel%, spillover fraction, and alpha diagnostics."""
    preds_f = np.asarray(preds, dtype=np.float64)
    targets_f = np.asarray(targets, dtype=np.float64)
    gt_total_f = np.asarray(gt_total_raw, dtype=np.float64)
    alpha_f = np.asarray(alpha_t, dtype=np.float64)
    masses_f = np.asarray(zone_masses, dtype=np.float64)
    wifi_f = np.asarray(wifi_frames, dtype=np.float64)

    if preds_f.shape != targets_f.shape or preds_f.ndim != 2 or preds_f.shape[1] != 5:
        raise ValueError(
            f"Expected preds and targets shaped (N, 5), got {preds_f.shape} and {targets_f.shape}"
        )
    if not np.allclose(targets_f.sum(axis=1), gt_total_f, atol=1e-4):
        raise AssertionError("GT identity failed: sum(S1..S5) != Total in evaluated split.")

    metrics: Dict[str, Any] = {}
    for i in range(5):
        diff = preds_f[:, i] - targets_f[:, i]
        metrics[f"s{i + 1}_mae"] = float(np.mean(np.abs(diff)))
        metrics[f"s{i + 1}_mse"] = float(np.mean(diff ** 2))

    total_preds = preds_f.sum(axis=1)
    total_targets = targets_f.sum(axis=1)
    total_diff = total_preds - total_targets
    total_mae = float(np.mean(np.abs(total_diff)))
    metrics["total_mae"] = total_mae
    metrics["total_mse"] = float(np.mean(total_diff ** 2))

    denom = np.maximum(total_targets, 1e-6)
    total_mape = float(np.mean(np.abs(total_diff) / denom) * 100.0)
    metrics["total_mape"] = total_mape
    metrics["total_acc"] = float(100.0 - total_mape)

    seen_idx = [int(i) for i in seen_indices]
    unseen_idx = [int(i) for i in unseen_indices]

    if seen_idx:
        seen_diff = preds_f[:, seen_idx].sum(axis=1) - targets_f[:, seen_idx].sum(axis=1)
        metrics["seen_mae"] = float(np.mean(np.abs(seen_diff)))
    else:
        metrics["seen_mae"] = 0.0

    if unseen_idx:
        unseen_diff = preds_f[:, unseen_idx].sum(axis=1) - targets_f[:, unseen_idx].sum(axis=1)
        blind_u_mae = float(np.mean(np.abs(unseen_diff)))
        blind_d_mae = float(np.mean(np.sum(np.abs(preds_f[:, unseen_idx] - targets_f[:, unseen_idx]), axis=1)))
    else:
        blind_u_mae = 0.0
        blind_d_mae = 0.0

    metrics["unseen_mae"] = blind_u_mae
    metrics["blind_u_mae"] = blind_u_mae
    metrics["blind_d_mae"] = blind_d_mae

    sum_zone_mae = float(sum(metrics[f"s{i + 1}_mae"] for i in range(5)))
    metrics["sum_zone_mae"] = sum_zone_mae
    metrics["sum_mae"] = sum_zone_mae

    cancel_ratio = float(1.0 - total_mae / max(sum_zone_mae, 1e-12))
    metrics["cancel_ratio"] = cancel_ratio
    metrics["cancel_pct"] = float(cancel_ratio * 100.0)

    if use_spillover_sink:
        mass_sum = np.maximum(masses_f.sum(axis=1), 1e-12)
        spillover_energy_fraction: Optional[float] = float(np.mean(masses_f[:, 0] / mass_sum))
    else:
        spillover_energy_fraction = None

    # Physical alpha_t tracking diagnostics against sum(gt_total) / (sum(relu(W_t)) + 1e-6)
    wifi_energy = np.sum(np.maximum(wifi_f, 0.0), axis=tuple(range(1, wifi_f.ndim)))
    true_gt_ratio_t = total_targets / (wifi_energy + 1e-6)

    alpha_std = float(np.std(alpha_f)) if alpha_f.size > 0 else 0.0
    gt_ratio_std = float(np.std(true_gt_ratio_t)) if true_gt_ratio_t.size > 0 else 0.0
    is_constant = bool(alpha_std < 1e-12)

    if (
        alpha_f.size >= 2
        and np.all(np.isfinite(alpha_f))
        and np.all(np.isfinite(true_gt_ratio_t))
        and not is_constant
        and gt_ratio_std >= 1e-12
    ):
        pearson_res = scistats.pearsonr(alpha_f, true_gt_ratio_t)
        spearman_res = scistats.spearmanr(alpha_f, true_gt_ratio_t)
        corr_pearson = _finite_or_none(pearson_res.statistic)
        corr_spearman = _finite_or_none(spearman_res.statistic)
    else:
        corr_pearson = None
        corr_spearman = None

    alpha_tracking = {
        "alpha_mean": _finite_or_none(np.mean(alpha_f)) if alpha_f.size > 0 else None,
        "alpha_std": _finite_or_none(alpha_std),
        "alpha_min": _finite_or_none(np.min(alpha_f)) if alpha_f.size > 0 else None,
        "alpha_max": _finite_or_none(np.max(alpha_f)) if alpha_f.size > 0 else None,
        "is_constant": is_constant,
        "corr_pearson": corr_pearson,
        "corr_spearman": corr_spearman,
    }

    return {
        "metrics": metrics,
        "spillover_energy_fraction": spillover_energy_fraction,
        "alpha_tracking": alpha_tracking,
        "num_samples": int(len(targets_f)),
        "gt_identity_verified": True,
    }


_CONTRACT_INT_KEYS = ("window_len", "fusion_video_scheme", "output_size", "feat_channels", "res_hidden_dim", "blackbox_hidden_dim")
_CONTRACT_BOOL_KEYS = ("use_spillover_sink", "use_zone_gain", "learn_ridge_params", "visible_residual")
_CONTRACT_FLOAT_KEYS = ("gamma", "mask_temp", "alpha_min", "alpha_max", "mass_eps", "delta_max", "visible_res_max")
_CONTRACT_STR_KEYS = ("split_protocol", "pad_mode", "mode", "encoder_type")
_CONTRACT_LIST_KEYS = ("video_list", "seen_indices", "unseen_indices")


def _resolve_cli_wifi_file(wifi_file: str) -> str:
    """Resolve explicit directory-prefixed relative paths against CWD; keep bare names relative to data_dir."""
    raw = Path(wifi_file)
    if raw.is_absolute():
        return str(raw)
    if len(raw.parts) > 1 or "/" in wifi_file or "\\" in wifi_file:
        return str(raw.resolve())
    return wifi_file


def validate_checkpoint_contract(
    ckpt: Dict[str, Any],
    datamodule: CausalCalibDataModule,
    model: torch.nn.Module,
    expected_split_protocol: Optional[str] = None,
    expected_video_list: Optional[Sequence[int]] = None,
    expected_window_len: Optional[int] = None,
    expected_use_spillover_sink: Optional[bool] = None,
) -> None:
    """Strictly validate every inference-affecting checkpoint parameter against config and CLI guards."""
    validate_datamodule_model_contract(datamodule, model)
    ckpt_hp = to_native_python(
        ckpt.get("r3_eval_contract") or ckpt.get("hyper_parameters") or {}
    )
    dm_hp = to_native_python(dict(datamodule.hparams))
    net = model.net  # type: ignore[attr-defined]
    actual_contract = to_native_python(
        model.build_eval_contract()  # type: ignore[attr-defined]
        if hasattr(model, "build_eval_contract")
        else net.get_eval_contract()
    )
    actual_contract["split_protocol"] = str(dm_hp["split_protocol"])
    actual_contract["window_len"] = int(dm_hp["window_len"])
    actual_contract["pad_mode"] = str(dm_hp["pad_mode"])
    actual_contract["video_list"] = [int(x) for x in dm_hp["video_list"]]
    actual_contract["fusion_video_scheme"] = int(dm_hp["fusion_video_scheme"])

    for name in _CONTRACT_STR_KEYS:
        if name not in ckpt_hp or ckpt_hp[name] is None:
            raise ValueError(f"Checkpoint contract missing required key '{name}'.")
        if str(ckpt_hp[name]) != str(actual_contract[name]):
            raise ValueError(
                f"Checkpoint contract mismatch for '{name}': ckpt={ckpt_hp[name]!r} != config={actual_contract[name]!r}"
            )

    for name in _CONTRACT_INT_KEYS:
        if name not in ckpt_hp or ckpt_hp[name] is None:
            raise ValueError(f"Checkpoint contract missing required key '{name}'.")
        if int(ckpt_hp[name]) != int(actual_contract[name]):
            raise ValueError(
                f"Checkpoint contract mismatch for '{name}': ckpt={ckpt_hp[name]} != config={actual_contract[name]}"
            )

    for name in _CONTRACT_BOOL_KEYS:
        if name not in ckpt_hp or ckpt_hp[name] is None:
            raise ValueError(f"Checkpoint contract missing required key '{name}'.")
        if bool(ckpt_hp[name]) != bool(actual_contract[name]):
            raise ValueError(
                f"Checkpoint contract mismatch for '{name}': ckpt={ckpt_hp[name]} != config={actual_contract[name]}"
            )

    for name in _CONTRACT_FLOAT_KEYS:
        if name not in ckpt_hp or ckpt_hp[name] is None:
            raise ValueError(f"Checkpoint contract missing required key '{name}'.")
        if not math.isclose(
            float(ckpt_hp[name]),
            float(actual_contract[name]),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Checkpoint contract mismatch for '{name}': ckpt={ckpt_hp[name]!r} != config={actual_contract[name]!r}"
            )

    for name in _CONTRACT_LIST_KEYS:
        if name not in ckpt_hp or ckpt_hp[name] is None:
            raise ValueError(f"Checkpoint contract missing required key '{name}'.")
        if [int(x) for x in ckpt_hp[name]] != [int(x) for x in actual_contract[name]]:
            raise ValueError(
                f"Checkpoint contract mismatch for '{name}': ckpt={ckpt_hp[name]} != config={actual_contract[name]}"
            )

    if expected_split_protocol is not None and str(ckpt_hp["split_protocol"]) != str(expected_split_protocol):
        raise ValueError(
            f"CLI contract mismatch for 'split_protocol': ckpt={ckpt_hp['split_protocol']!r} "
            f"!= expected={expected_split_protocol!r}"
        )
    if expected_video_list is not None and [int(x) for x in ckpt_hp["video_list"]] != [int(x) for x in expected_video_list]:
        raise ValueError(
            f"CLI contract mismatch for 'video_list': ckpt={ckpt_hp['video_list']} "
            f"!= expected={list(expected_video_list)}"
        )
    if expected_window_len is not None and int(ckpt_hp["window_len"]) != int(expected_window_len):
        raise ValueError(
            f"CLI contract mismatch for 'window_len': ckpt={ckpt_hp['window_len']} "
            f"!= expected={int(expected_window_len)}"
        )
    if expected_use_spillover_sink is not None and bool(ckpt_hp["use_spillover_sink"]) != bool(expected_use_spillover_sink):
        raise ValueError(
            f"CLI contract mismatch for 'use_spillover_sink': ckpt={ckpt_hp['use_spillover_sink']} "
            f"!= expected={bool(expected_use_spillover_sink)}"
        )


def _save_r3_npz(
    npz_path: Optional[str],
    preds: np.ndarray,
    targets: np.ndarray,
    alpha_t: np.ndarray,
    zone_masses: np.ndarray,
    masks: np.ndarray,
    timestamps: np.ndarray,
) -> Optional[str]:
    if not npz_path:
        return None
    out_path = Path(npz_path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_name(out_path.name + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        preds=np.asarray(preds, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        alpha_t=np.asarray(alpha_t, dtype=np.float32),
        zone_masses=np.asarray(zone_masses, dtype=np.float32),
        masks=np.asarray(masks, dtype=np.float32),
        timestamps=np.asarray(timestamps, dtype=np.int64),
    )
    return str(out_path)


@torch.no_grad()
def _run_split_eval(
    model: torch.nn.Module,
    datamodule: CausalCalibDataModule,
    split: str,
    device: torch.device,
    wifi_file_label: str,
    ckpt_path: str,
    npz_path: Optional[str],
) -> Dict[str, Any]:
    if split == "train":
        loader = datamodule.train_dataloader()
    elif split == "val":
        loader = datamodule.val_dataloader()
        if isinstance(loader, list) and len(loader) == 0:
            raise ValueError("Validation split is empty.")
    elif split == "test":
        loader = datamodule.test_dataloader()
    else:
        raise ValueError(f"Unsupported split: {split}")

    # Disable shuffling for chronological export on train split
    if split == "train":
        from torch.utils.data import DataLoader

        loader = DataLoader(
            dataset=datamodule.data_train,
            batch_size=datamodule.batch_size_per_device,
            num_workers=0,
            pin_memory=False,
            shuffle=False,
        )

    raw_gt = scio.loadmat(os.path.join(datamodule.hparams.data_dir, datamodule.hparams.label_file))[
        "gt_counts"
    ]

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    alpha_list: List[np.ndarray] = []
    masses_list: List[np.ndarray] = []
    ts_list: List[np.ndarray] = []
    wifi_t_list: List[np.ndarray] = []
    masks_np: Optional[np.ndarray] = None

    for batch in loader:
        wifi_win = batch["wifi_window"].to(device)
        vis_win = batch["vis_preds_window"].to(device)
        valid_mask = batch["window_valid_mask"].to(device)
        win_ts = batch["window_timestamps"].to(device)

        out = model(
            wifi_window=wifi_win,
            vis_preds_window=vis_win,
            window_valid_mask=valid_mask,
            window_timestamps=win_ts,
            prev_wifi_frame=batch["prev_wifi_frame"].to(device) if "prev_wifi_frame" in batch else None,
            prev_vis_preds_frame=batch["prev_vis_preds_frame"].to(device) if "prev_vis_preds_frame" in batch else None,
            prev_window_valid_mask=batch["prev_window_valid_mask"].to(device) if "prev_window_valid_mask" in batch else None,
            prev_window_timestamps=batch["prev_window_timestamps"].to(device) if "prev_window_timestamps" in batch else None,
            has_prev_t=batch["has_prev_t"].to(device) if "has_prev_t" in batch else None,
        )
        preds_list.append(out["preds"].detach().cpu().numpy())
        targets_list.append(batch["target"].numpy())
        alpha_list.append(out["alpha_t"].detach().cpu().numpy())
        masses_list.append(out["zone_masses"].detach().cpu().numpy())
        ts_list.append(batch["timestamp"].numpy())
        wifi_t_list.append(batch["wifi_window"][:, -1].numpy())
        if masks_np is None:
            masks_np = out["masks"].detach().cpu().numpy()

    preds = np.concatenate(preds_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    alpha_t = np.concatenate(alpha_list, axis=0)
    zone_masses = np.concatenate(masses_list, axis=0)
    timestamps = np.concatenate(ts_list, axis=0).astype(np.int64)
    wifi_frames = np.concatenate(wifi_t_list, axis=0)
    assert masks_np is not None

    gt_total_raw = raw_gt[timestamps, 5]
    net = model.net  # type: ignore[attr-defined]

    computed = compute_r3_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        seen_indices=list(net.seen_indices),
        unseen_indices=list(net.unseen_indices),
        alpha_t=alpha_t,
        zone_masses=zone_masses,
        wifi_frames=wifi_frames,
        use_spillover_sink=bool(net.use_spillover_sink),
    )

    saved_npz = _save_r3_npz(
        npz_path=npz_path,
        preds=preds,
        targets=targets,
        alpha_t=alpha_t,
        zone_masses=zone_masses,
        masks=masks_np,
        timestamps=timestamps,
    )

    result: Dict[str, Any] = {
        "ckpt_path": str(ckpt_path),
        "split": str(split),
        "split_protocol": str(datamodule.hparams.split_protocol),
        "window_len": int(datamodule.hparams.window_len),
        "pad_mode": str(datamodule.hparams.pad_mode),
        "mode": str(net.mode),
        "encoder_type": str(net.encoder_type),
        "use_spillover_sink": bool(net.use_spillover_sink),
        "use_zone_gain": bool(net.use_zone_gain),
        "wifi_file": str(wifi_file_label),
        "fusion_video_scheme": int(datamodule.hparams.fusion_video_scheme),
        "video_list": [int(x) for x in datamodule.hparams.video_list],
        "seen_cameras": [int(c) for c in net.visible_cameras],
        "unseen_zones": [f"S{i + 1}" for i in net.unseen_indices],
        **computed,
    }
    if saved_npz is not None:
        result["preds_npz"] = saved_npz
    return result


def evaluate_r3_checkpoint(args: argparse.Namespace) -> Dict[str, Any]:
    project_root = rootutils.find_root(search_from=__file__, indicator=".project-root")
    config_dir = str(project_root / "configs")

    overrides = list(args.override or [])
    if args.experiment:
        overrides = [f"experiment={args.experiment}"] + overrides
    if args.data_dir:
        overrides.append(f"data.data_dir='{Path(args.data_dir).resolve().as_posix()}'")
    resolved_r1_dir: Optional[Path] = None
    resolved_r1_mats: List[Path] = []
    if args.r1_wifi_dir:
        resolved_r1_dir = Path(args.r1_wifi_dir).resolve()
        if not resolved_r1_dir.is_dir():
            raise FileNotFoundError(f"R1 WiFi directory not found: {resolved_r1_dir}")
        resolved_r1_mats = sorted(p.resolve() for p in resolved_r1_dir.glob("*.mat"))
        if not resolved_r1_mats:
            raise FileNotFoundError(f"No .mat files found in R1 WiFi directory: {resolved_r1_dir}")

    if args.wifi_file:
        wf_resolved = _resolve_cli_wifi_file(args.wifi_file)
        if Path(wf_resolved).is_absolute() or "/" in wf_resolved or "\\" in wf_resolved:
            overrides.append(f"data.wifi_file='{Path(wf_resolved).as_posix()}'")
        else:
            overrides.append(f"data.wifi_file={wf_resolved}")
    elif resolved_r1_mats:
        overrides.append(f"data.wifi_file='{resolved_r1_mats[0].as_posix()}'")
    if args.vis_preds_cache:
        overrides.append(f"data.vis_preds_cache_path='{Path(args.vis_preds_cache).resolve().as_posix()}'")
    if args.batch_size is not None:
        overrides.append(f"data.batch_size={int(args.batch_size)}")

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name=args.config_name, overrides=overrides)

    with open_dict(cfg):
        cfg.paths.root_dir = str(project_root)
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.data.shuffle_train = False

    datamodule: CausalCalibDataModule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Expected Lightning checkpoint dict with 'state_dict' at {args.ckpt}")

    validate_checkpoint_contract(
        ckpt=ckpt,
        datamodule=datamodule,
        model=model,
        expected_split_protocol=args.expected_split_protocol,
        expected_video_list=args.expected_video_list,
        expected_window_len=args.expected_window_len,
        expected_use_spillover_sink=args.expected_use_spillover_sink,
    )

    model.load_state_dict(ckpt["state_dict"], strict=True)
    device = resolve_device(args.device)
    model = model.to(device)
    model.eval()

    datamodule.prepare_data()
    datamodule.setup(stage=args.split)

    if resolved_r1_dir is not None:
        r1_results: Dict[str, Any] = {}
        for mat_path in resolved_r1_mats:
            datamodule.reload_wifi(str(mat_path))
            npz_out = None
            if args.save_preds_npz:
                base = Path(args.save_preds_npz)
                if base.suffix == ".npz":
                    npz_out = str(base.with_name(f"{base.stem}_{mat_path.stem}.npz"))
                else:
                    npz_out = str(base / f"{mat_path.stem}.npz")
            r1_results[mat_path.name] = _run_split_eval(
                model=model,
                datamodule=datamodule,
                split=args.split,
                device=device,
                wifi_file_label=str(mat_path),
                ckpt_path=str(args.ckpt),
                npz_path=npz_out,
            )

        net = model.net
        return {
            "ckpt_path": str(args.ckpt),
            "split": str(args.split),
            "split_protocol": str(datamodule.hparams.split_protocol),
            "window_len": int(datamodule.hparams.window_len),
            "pad_mode": str(datamodule.hparams.pad_mode),
            "mode": str(net.mode),
            "encoder_type": str(net.encoder_type),
            "use_spillover_sink": bool(net.use_spillover_sink),
            "use_zone_gain": bool(net.use_zone_gain),
            "r1_wifi_dir": str(resolved_r1_dir),
            "r1_ap_dropout_results": r1_results,
        }

    return _run_split_eval(
        model=model,
        datamodule=datamodule,
        split=args.split,
        device=device,
        wifi_file_label=str(datamodule.hparams.wifi_file),
        ckpt_path=str(args.ckpt),
        npz_path=args.save_preds_npz,
    )


def _parse_optional_bool(value: str) -> bool:
    low = value.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified evaluator and artifact exporter for HDANet Route 3 checkpoints."
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Lightning .ckpt file.")
    parser.add_argument("--config-name", type=str, default="train.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Hydra override (repeatable).",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--wifi-file", type=str, default=None)
    parser.add_argument("--r1-wifi-dir", type=str, default=None)
    parser.add_argument("--vis-preds-cache", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-preds-npz", type=str, default=None)
    parser.add_argument("--expected-split-protocol", type=str, default=None)
    parser.add_argument("--expected-video-list", type=int, nargs="+", default=None)
    parser.add_argument("--expected-window-len", type=int, default=None)
    parser.add_argument(
        "--expected-use-spillover-sink", type=_parse_optional_bool, default=None
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = evaluate_r3_checkpoint(args)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
