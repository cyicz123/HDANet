import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import hydra
import numpy as np
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.fusion_datamodule import (
    FusionArrayDataset,
    FusionDataModule,
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.pretrained_utils import load_pretrained_state_dict
from src.utils import validate_datamodule_model_contract


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _save_preds_npz(
    npz_path: Optional[str],
    preds: np.ndarray,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    indices: np.ndarray,
    seen_cameras: Sequence[int],
    unseen_zones: Sequence[str],
) -> Optional[str]:
    if not npz_path:
        return None
    out_path = Path(npz_path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_name(out_path.name + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unseen_indices = np.asarray([int(z[1:]) - 1 for z in unseen_zones], dtype=np.int64)
    np.savez(
        out_path,
        preds=np.asarray(preds, dtype=np.float64),
        targets=np.asarray(targets, dtype=np.float64),
        gt_total_raw=np.asarray(gt_total_raw, dtype=np.float64),
        indices=np.asarray(indices, dtype=np.int64),
        seen_cameras=np.asarray(list(seen_cameras), dtype=np.int64),
        unseen_indices=unseen_indices,
    )
    return str(out_path)


def compute_crowd_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gt_total_raw: np.ndarray,
    video_list: Sequence[int],
    fusion_video_scheme: int,
) -> Dict[str, Any]:
    """Compute canonical 5-zone, total, MAPE/Acc, seen, unseen, sum_zone_mae, and cancel_ratio."""
    preds_f = np.asarray(preds, dtype=np.float64)
    targets_f = np.asarray(targets, dtype=np.float64)
    gt_total_f = np.asarray(gt_total_raw, dtype=np.float64)

    if preds_f.shape != targets_f.shape or preds_f.ndim != 2 or preds_f.shape[1] != 5:
        raise ValueError(
            f"Expected preds and targets shaped (N, 5), got {preds_f.shape} and {targets_f.shape}"
        )
    if not np.allclose(targets_f.sum(axis=1), gt_total_f, atol=1e-4):
        raise AssertionError("GT identity failed: sum(S1..S5) != Total in evaluated split.")

    metrics: Dict[str, float] = {}
    for i in range(5):
        diff = preds_f[:, i] - targets_f[:, i]
        metrics[f"s{i + 1}_mae"] = float(np.mean(np.abs(diff)))
        metrics[f"s{i + 1}_mse"] = float(np.mean(diff ** 2))

    total_preds = preds_f.sum(axis=1)
    total_targets = targets_f.sum(axis=1)
    total_diff = total_preds - total_targets
    metrics["total_mae"] = float(np.mean(np.abs(total_diff)))
    metrics["total_mse"] = float(np.mean(total_diff ** 2))

    denom = np.maximum(total_targets, 1e-6)
    total_mape = float(np.mean(np.abs(total_diff) / denom) * 100.0)
    metrics["total_mape"] = total_mape
    metrics["total_acc"] = float(100.0 - total_mape)

    input_cameras = [int(c) for c in list(video_list)[:fusion_video_scheme]]
    seen_indices = [c - 1 for c in input_cameras if 1 <= c <= 5]
    unseen_indices = [i for i in range(5) if i not in seen_indices]

    if seen_indices:
        seen_diff = preds_f[:, seen_indices].sum(axis=1) - targets_f[:, seen_indices].sum(axis=1)
        metrics["seen_mae"] = float(np.mean(np.abs(seen_diff)))
    else:
        metrics["seen_mae"] = 0.0

    if unseen_indices:
        unseen_diff = preds_f[:, unseen_indices].sum(axis=1) - targets_f[:, unseen_indices].sum(axis=1)
        metrics["unseen_mae"] = float(np.mean(np.abs(unseen_diff)))
    else:
        metrics["unseen_mae"] = 0.0

    sum_zone_mae = float(sum(metrics[f"s{i + 1}_mae"] for i in range(5)))
    metrics["sum_zone_mae"] = sum_zone_mae
    metrics["cancel_ratio"] = float(1.0 - metrics["total_mae"] / max(sum_zone_mae, 1e-12))

    return {
        "metrics": metrics,
        "seen_cameras": input_cameras,
        "unseen_zones": [f"S{i + 1}" for i in unseen_indices],
        "num_samples": int(len(targets_f)),
        "gt_identity_verified": True,
    }


_KERNEL_CONTRACT_CFG_MAP = (
    ("kernel_type", "model.net.kernel_type"),
    ("causal_k", "model.net.causal_k"),
    ("exp_tau", "model.net.exp_tau"),
    ("use_scale", "model.net.use_scale"),
    ("use_bias", "model.net.use_bias"),
    ("init_mode", "model.net.init_mode"),
    ("nonneg_output", "model.net.kernel_nonneg_output"),
    ("dw_hidden_channels", "model.net.dw_hidden_channels"),
)

_DATA_CONTRACT_CFG_MAP = (
    ("wifi_file", ("data.wifi_file",)),
    ("causal_window_k", ("data.causal_window_k",)),
    ("drop_incomplete_train_prefix", ("data.drop_incomplete_train_prefix",)),
    ("max_k_ref", ("data.max_k_ref",)),
    ("inherent_wifi_window_s", ("data.inherent_wifi_window_s",)),
    ("split_protocol", ("data.split_protocol",)),
    (
        "fusion_video_scheme",
        ("data.fusion_video_scheme", "model.net.fusion_config.fusion_video_scheme"),
    ),
    (
        "video_indices",
        ("data.video_list", "model.net.fusion_config.video_indices"),
    ),
)


def _extract_override_keys(overrides: Sequence[str]) -> Set[str]:
    keys: Set[str] = set()
    for ov in overrides:
        item = str(ov).strip()
        if not item:
            continue
        if item.startswith("~"):
            keys.add(item[1:].split("=", 1)[0])
        else:
            keys.add(item.lstrip("+").split("=", 1)[0])
    return keys


def _load_sibling_hydra_config(ckpt_path: str) -> Optional[Any]:
    p = Path(ckpt_path).resolve()
    candidates = [
        p.parent.parent / ".hydra" / "config.yaml",
        p.parent / ".hydra" / "config.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            return OmegaConf.load(str(cand))
    return None


def _values_equal(key: str, expected: Any, actual: Any) -> bool:
    if key == "exp_tau":
        if expected is None or actual is None:
            return expected == actual
        return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-12)
    if key == "wifi_file":
        return os.path.basename(str(expected)) == os.path.basename(str(actual))
    if key in ("video_indices", "video_list"):
        if expected is None or actual is None:
            return expected == actual
        return [int(x) for x in expected] == [int(x) for x in actual]
    if key in ("causal_k", "causal_window_k", "inherent_wifi_window_s", "fusion_video_scheme"):
        return int(expected) == int(actual)
    return expected == actual


def resolve_and_apply_fusion_ckpt_contract(
    ckpt_path: str,
    cfg: Any,
    overrides: Sequence[str],
) -> Tuple[Any, Optional[int], Optional[Dict[str, Any]]]:
    """Load fusion checkpoint, enforce ``m02_contract`` against explicit overrides, and resolve seed.

    Returns ``(raw_ckpt, resolved_seed, contract)``.
    ``resolved_seed`` is strictly taken from ``ckpt['m02_contract']['train_seed']`` (preserving
    explicit ``None``), falling back to sibling ``.hydra/config.yaml`` if absent, and ``None``
    otherwise — never fabricating Hydra's default ``42``.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    contract = ckpt.get("m02_contract") if isinstance(ckpt, dict) else None
    sibling_cfg = _load_sibling_hydra_config(ckpt_path)

    if isinstance(contract, dict) and "train_seed" in contract:
        raw_seed = contract["train_seed"]
        resolved_seed: Optional[int] = None if raw_seed is None else int(raw_seed)
    elif sibling_cfg is not None and "seed" in sibling_cfg:
        raw_seed = sibling_cfg.get("seed")
        resolved_seed = None if raw_seed is None else int(raw_seed)
    else:
        resolved_seed = None

    explicit_keys = _extract_override_keys(overrides)

    if isinstance(contract, dict):
        k_contract = contract.get("kernel")
        if isinstance(k_contract, dict) and OmegaConf.select(cfg, "model.net.kernel_type") is not None:
            eff_ktype = k_contract.get("kernel_type")
            mismatches: List[str] = []
            with open_dict(cfg):
                for c_key, cfg_key in _KERNEL_CONTRACT_CFG_MAP:
                    if c_key not in k_contract:
                        continue
                    if c_key == "exp_tau" and eff_ktype != "fixed_trunc_exp":
                        continue
                    expected_val = k_contract[c_key]
                    if cfg_key in explicit_keys:
                        actual_val = OmegaConf.select(cfg, cfg_key)
                        if not _values_equal(c_key, expected_val, actual_val):
                            mismatches.append(
                                f"{cfg_key}: override={actual_val!r} != ckpt={expected_val!r}"
                            )
                    else:
                        OmegaConf.update(cfg, cfg_key, expected_val, force_add=True)
            if mismatches:
                raise ValueError(
                    f"Checkpoint m02_contract kernel conflict for {ckpt_path}: "
                    + "; ".join(mismatches)
                )

        d_contract = contract.get("data")
        if isinstance(d_contract, dict):
            mismatches = []
            with open_dict(cfg):
                for c_key, cfg_keys in _DATA_CONTRACT_CFG_MAP:
                    if c_key == "video_indices":
                        raw_val = d_contract.get("video_indices", d_contract.get("video_list"))
                        if raw_val is None:
                            continue
                        expected_val: Any = [int(x) for x in raw_val]
                    elif c_key in d_contract:
                        expected_val = d_contract[c_key]
                    else:
                        continue
                    for cfg_key in cfg_keys:
                        if cfg_key in explicit_keys:
                            actual_val = OmegaConf.select(cfg, cfg_key)
                            if not _values_equal(c_key, expected_val, actual_val):
                                mismatches.append(
                                    f"{cfg_key}: override={actual_val!r} != ckpt={expected_val!r}"
                                )
                        elif OmegaConf.select(cfg, cfg_key) is not None or cfg_key.startswith("data."):
                            OmegaConf.update(cfg, cfg_key, expected_val, force_add=True)
            if mismatches:
                raise ValueError(
                    f"Checkpoint m02_contract data conflict for {ckpt_path}: "
                    + "; ".join(mismatches)
                )

    return ckpt, resolved_seed, contract if isinstance(contract, dict) else None


@torch.no_grad()
def evaluate_fusion_ckpt(args: argparse.Namespace) -> Dict[str, Any]:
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

    ckpt, resolved_seed, _ = resolve_and_apply_fusion_ckpt_contract(
        ckpt_path=args.ckpt,
        cfg=cfg,
        overrides=list(args.override or []),
    )

    datamodule: FusionDataModule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    validate_datamodule_model_contract(datamodule, model)

    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    device = resolve_device(args.device)
    model = model.to(device)
    model.eval()

    datamodule.prepare_data()
    datamodule.setup(stage=args.split)

    if args.split == "test":
        loader = datamodule.test_dataloader()
    elif args.split == "val":
        loader = datamodule.val_dataloader()
        if isinstance(loader, list) and len(loader) == 0:
            raise ValueError("Validation split is empty (e.g. legacy_val_is_none=True).")
    else:
        raise ValueError(f"Unsupported split: {args.split}")

    split_indices = datamodule.split_indices.get(args.split)
    raw_gt = scio.loadmat(os.path.join(datamodule.hparams.data_dir, datamodule.hparams.label_file))[
        "gt_counts"
    ]
    gt_total_raw = raw_gt[split_indices, 5]

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for (wdm, vid), target in loader:
        out = model((wdm.to(device), vid.to(device))).detach().cpu().numpy()
        preds_list.append(out)
        targets_list.append(target.numpy())

    preds = np.concatenate(preds_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)

    computed = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=list(datamodule.hparams.video_list),
        fusion_video_scheme=int(datamodule.hparams.fusion_video_scheme),
    )

    saved_npz = _save_preds_npz(
        npz_path=args.save_preds_npz,
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        indices=split_indices,
        seen_cameras=computed["seen_cameras"],
        unseen_zones=computed["unseen_zones"],
    )

    result = {
        "mode": "fusion",
        "ckpt_path": str(args.ckpt),
        "split_protocol": str(datamodule.hparams.split_protocol),
        "split": args.split,
        "fusion_video_scheme": int(datamodule.hparams.fusion_video_scheme),
        "video_list": [int(x) for x in datamodule.hparams.video_list],
        "seed": resolved_seed,
        **computed,
    }
    if hasattr(model.net, "causal_kernel"):
        result["causal_window_k"] = int(model.net.causal_k)
        result["kernel_type"] = str(model.net.kernel_type)
        result["exp_tau"] = (
            float(model.net.exp_tau) if model.net.kernel_type == "fixed_trunc_exp" else None
        )
        result["learned_weights"] = model.net.export_kernel_weights()
        result["kernel_info"] = model.net.export_kernel_info()
    if saved_npz is not None:
        result["preds_npz"] = saved_npz
    return result


@torch.no_grad()
def evaluate_wifi_only_ckpt(args: argparse.Namespace) -> Dict[str, Any]:
    project_root = rootutils.find_root(indicator=".project-root")
    data_dir = args.data_dir or str(project_root / "data" / "adca")

    trainidx, testidx = load_split_indices(os.path.join(data_dir, args.index_file))
    wifi_all = load_wifi_array(os.path.join(data_dir, args.wifi_file))
    labels_all = load_labels_array(os.path.join(data_dir, args.label_file))
    raw_gt = scio.loadmat(os.path.join(data_dir, args.label_file))["gt_counts"]

    if args.split_protocol == "legacy_swap":
        if args.split == "train":
            split_idx = trainidx
        elif args.split == "test":
            split_idx = testidx
        else:
            raise ValueError("legacy_swap has no separate val split for wifi_only evaluation.")
    else:
        tr_idx, va_idx, te_idx = get_protocol_b_splits()
        split_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
        split_idx = split_map[args.split]

    dataset = FusionArrayDataset(wifi_all, None, labels_all, indices=split_idx)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = resolve_device(args.device)
    model = DetectionLeNet(output_size=5, use_attention=args.use_attention)
    required_prefixes = (
        ("conv1.", "conv2.", "tse.", "fc1.", "fc2.", "fc3.")
        if args.use_attention
        else ("conv1.", "conv2.", "fc1.", "fc2.", "fc3.")
    )
    expected_split_protocol = (
        "contiguous_guard" if args.split_protocol == "contiguous_guard" else None
    )
    load_pretrained_state_dict(
        model,
        args.wifi_only_ckpt,
        required_prefixes=required_prefixes,
        expected_split_protocol=expected_split_protocol,
    )
    model = model.to(device)
    model.eval()

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for (wdm, _), target in loader:
        out = model(wdm.to(device)).detach().cpu().numpy()
        preds_list.append(out)
        targets_list.append(target.numpy())

    preds = np.concatenate(preds_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    gt_total_raw = raw_gt[split_idx, 5]

    computed = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=list(args.video_list),
        fusion_video_scheme=int(args.fusion_video_scheme),
    )

    saved_npz = _save_preds_npz(
        npz_path=args.save_preds_npz,
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        indices=split_idx,
        seen_cameras=computed["seen_cameras"],
        unseen_zones=computed["unseen_zones"],
    )

    result = {
        "mode": "wifi_only",
        "ckpt_path": str(args.wifi_only_ckpt),
        "split_protocol": args.split_protocol,
        "split": args.split,
        "fusion_video_scheme": int(args.fusion_video_scheme),
        "video_list": [int(x) for x in args.video_list],
        "seed": None,
        **computed,
    }
    if saved_npz is not None:
        result["preds_npz"] = saved_npz
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified offline evaluation for fusion Lightning checkpoints and WiFi-only checkpoints."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", type=str, help="Path to Lightning fusion checkpoint (.ckpt)")
    group.add_argument(
        "--wifi-only-ckpt", type=str, help="Path to unimodal DetectionLeNet checkpoint (.pth)"
    )

    parser.add_argument("--config-name", type=str, default="train.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Hydra override (repeatable), e.g. -o data.split_protocol=contiguous_guard",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--split-protocol",
        choices=["legacy_swap", "contiguous_guard"],
        default="legacy_swap",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument(
        "--wifi-file", type=str, default="des_maps_wifi_fz15_sigma2_bs1_sw60.mat"
    )
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--fusion-video-scheme", type=int, default=3)
    parser.add_argument("--video-list", type=int, nargs="+", default=[3, 5, 4, 2, 1])
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--save-preds-npz", type=str, default=None)
    args = parser.parse_args()

    if args.wifi_only_ckpt:
        result = evaluate_wifi_only_ckpt(args)
    else:
        result = evaluate_fusion_ckpt(args)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
