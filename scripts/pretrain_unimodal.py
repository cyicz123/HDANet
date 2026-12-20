import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rootutils
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.causal_wifi_datamodule import (
    CausalWifiDataset,
    DEFAULT_MAX_K_REF,
    assert_causal_splits_disjoint,
    compute_indices_sha256,
    filter_causal_train_indices,
    resolve_inherent_wifi_window_s,
)
from src.data.fusion_datamodule import (
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
    reconstruct_full_video,
)
from src.models.components.causal_temporal_kernel import (
    VALID_INIT_MODES,
    VALID_KERNEL_TYPES,
    CausalTemporalKernel,
    CausalWifiNet,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34

DEFAULT_VIDEO_LR = {1: 9e-4, 2: 9e-4, 3: 8e-4, 4: 7e-4, 5: 1e-3}


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate_unimodal(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device)
        out = model(x).detach().cpu().numpy()
        preds_list.append(out)
        targets_list.append(y.numpy())

    preds = np.concatenate(preds_list, axis=0).astype(np.float64)
    targets = np.concatenate(targets_list, axis=0).astype(np.float64)

    mse = float(np.mean((preds - targets) ** 2))
    total_preds = preds.sum(axis=1)
    total_targets = targets.sum(axis=1)
    total_mae = float(np.mean(np.abs(total_preds - total_targets)))
    total_mse = float(np.mean((total_preds - total_targets) ** 2))

    result: Dict[str, Any] = {
        "loss": mse,
        "total_mae": total_mae,
        "total_mse": total_mse,
        "num_samples": int(len(targets)),
    }
    if preds.shape[1] > 1:
        for i in range(preds.shape[1]):
            result[f"s{i + 1}_mae"] = float(np.mean(np.abs(preds[:, i] - targets[:, i])))
            result[f"s{i + 1}_mse"] = float(np.mean((preds[:, i] - targets[:, i]) ** 2))
    return result


def train_single_unimodal(
    model: nn.Module,
    x_train: Optional[np.ndarray],
    y_train: Optional[np.ndarray],
    x_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    x_test: Optional[np.ndarray],
    y_test: Optional[np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    ckpt_path: Path,
    metadata: Dict[str, Any],
    min_select_epoch: int = 20,
    train_dataset: Optional[Dataset] = None,
    val_dataset: Optional[Dataset] = None,
    test_dataset: Optional[Dataset] = None,
    kernel_weight_decay: float = 0.0,
) -> Dict[str, Any]:
    if train_dataset is None:
        assert x_train is not None and y_train is not None
        train_dataset = TensorDataset(
            torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()
        )
    if val_dataset is None:
        assert x_val is not None and y_val is not None
        val_dataset = TensorDataset(
            torch.from_numpy(x_val).float(), torch.from_numpy(y_val).float()
        )
    if test_dataset is None:
        assert x_test is not None and y_test is not None
        test_dataset = TensorDataset(
            torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float()
        )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = model.to(device)
    criterion = nn.MSELoss()

    if isinstance(model, CausalWifiNet):
        kernel_params = [p for p in model.causal_kernel.parameters() if p.requires_grad]
        backbone_params = [p for p in model.lenet.parameters() if p.requires_grad]
        param_groups: List[Dict[str, Any]] = []
        if kernel_params:
            param_groups.append(
                {"params": kernel_params, "weight_decay": float(kernel_weight_decay)}
            )
        if backbone_params:
            param_groups.append({"params": backbone_params, "weight_decay": 0.0})
        optimizer = torch.optim.Adam(param_groups, lr=lr)
    else:
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=lr
        )

    best_val_mae = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Dict[str, Any] = {}
    effective_min_select_epoch = min(max(1, int(min_select_epoch)), epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()

        # Select strictly on Protocol B val split (never touch test during training)
        val_metrics = evaluate_unimodal(model, val_loader, device)
        if epoch >= effective_min_select_epoch and val_metrics["total_mae"] < best_val_mae:
            best_val_mae = val_metrics["total_mae"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = copy.deepcopy(val_metrics)

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    test_metrics = evaluate_unimodal(model, test_loader, device)

    extra_ckpt_fields: Dict[str, Any] = {}
    extra_summary_fields: Dict[str, Any] = {}
    if isinstance(model, CausalWifiNet):
        kernel_sd = {
            k: v.detach().cpu().clone() for k, v in model.causal_kernel.state_dict().items()
        }
        backbone_sd = {
            k: v.detach().cpu().clone() for k, v in model.lenet.state_dict().items()
        }
        learned_weights = model.causal_kernel.export_kernel_weights()
        kernel_info = model.causal_kernel.export_kernel_info()
        num_k_params = model.causal_kernel.num_trainable_parameters()
        # Keep "model" equal to DetectionLeNet state_dict for backward compatibility
        # with standard non-causal loaders when applicable.
        saved_model_sd = backbone_sd
        extra_ckpt_fields = {
            "causal_model_state_dict": best_state,
            "kernel_state_dict": kernel_sd,
            "wifi_backbone_state_dict": backbone_sd,
            "learned_weights": learned_weights,
            "kernel_info": kernel_info,
            "num_trainable_kernel_params": num_k_params,
        }
        extra_summary_fields = {
            "learned_weights": learned_weights,
            "kernel_info": kernel_info,
            "num_trainable_kernel_params": num_k_params,
        }
    else:
        saved_model_sd = best_state

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": saved_model_sd,
        "epoch": best_epoch,
        "metrics": {
            "val": best_val_metrics,
            "test": test_metrics,
        },
        "split_protocol": "contiguous_guard",
        "min_select_epoch": int(min_select_epoch),
        "effective_min_select_epoch": int(effective_min_select_epoch),
        **metadata,
        **extra_ckpt_fields,
    }
    torch.save(payload, ckpt_path)

    return {
        "ckpt_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "min_select_epoch": int(min_select_epoch),
        "effective_min_select_epoch": int(effective_min_select_epoch),
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        **metadata,
        **extra_summary_fields,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leak-free Protocol B (contiguous_guard) unimodal pretraining."
    )
    parser.add_argument("--modality", choices=["wifi", "video", "all"], default="all")
    parser.add_argument("--cameras", type=int, nargs="+", default=[3, 5, 4, 2, 1])
    parser.add_argument("--data-dir", type=str, default="data/adca")
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument(
        "--wifi-file",
        type=str,
        default="des_maps_wifi_fz15_sigma2_bs1_sw60.mat",
        help=(
            "WiFi density map .mat filename inside --data-dir. Note: "
            "des_maps_wifi_fz15_sigma2_bs1.mat is a ~30s sliding-window deduplicated-MAC "
            "density map (1 Hz, peak lag -14s), NOT an unwindowed 1s raw packet map; "
            "sw60.mat uses a 60s window (peak lag -28s)."
        ),
    )
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--img-dir", type=str, default="imgdata")
    parser.add_argument("--video-prefix", type=str, default="crop")
    parser.add_argument("--output-dir", type=str, default="logs/pretrain_proto_b")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--wifi-ckpt-name", type=str, default="wifi_lenet_sa_proto_b.pth")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--wifi-lr", type=float, default=1e-4)
    parser.add_argument("--video-lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-select-epoch", type=int, default=20)
    # M02 causal temporal kernel arguments (backward-compatible defaults)
    parser.add_argument(
        "--causal-k",
        type=int,
        default=1,
        help="Causal WiFi history stack length K ([t-K+1 .. t], oldest to newest). Protocol B allows K <= 46.",
    )
    parser.add_argument(
        "--kernel-type",
        choices=list(VALID_KERNEL_TYPES),
        default="identity",
        help="Causal temporal kernel type applied before unmodified DetectionLeNet.",
    )
    parser.add_argument(
        "--exp-tau",
        type=float,
        default=5.0,
        help="Decay time constant tau (seconds) for --kernel-type fixed_trunc_exp.",
    )
    parser.add_argument(
        "--max-k-ref",
        type=int,
        default=DEFAULT_MAX_K_REF,
        help="Reference max K for aligned train prefix dropping (drops t < max(causal_k-1, max_k_ref-1)).",
    )
    parser.add_argument(
        "--drop-incomplete-train-prefix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Drop incomplete train prefix samples t < max(causal_k-1, max_k_ref-1). "
            "Defaults to True when --causal-k > 1, and False for legacy --causal-k 1."
        ),
    )
    parser.add_argument(
        "--inherent-wifi-window-s",
        type=int,
        default=None,
        help=(
            "Inherent sliding window duration (s) of the WiFi input map for cross-split "
            "zero-overlap checking. Defaults to None (auto-inferred from --wifi-file: "
            "sw<N> -> N such as sw60 -> 60, bs1 -> 30; conflicts raise ValueError)."
        ),
    )
    parser.add_argument(
        "--kernel-weight-decay",
        type=float,
        default=0.0,
        help="Optional L2 weight decay applied exclusively to trainable causal kernel parameters.",
    )
    parser.add_argument(
        "--kernel-nonneg-output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply ReLU non-negativity clamp to causal kernel output before DetectionLeNet.",
    )
    parser.add_argument(
        "--kernel-init-mode",
        choices=list(VALID_INIT_MODES),
        default="recent",
        help="Initialization mode for --kernel-type learned_softmax.",
    )
    parser.add_argument(
        "--dw-hidden-channels",
        type=int,
        default=32,
        help="Hidden channels for --kernel-type learned_signed_dw (default 32 keeps params < 5000).",
    )
    args = parser.parse_args()

    setup_seed(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainidx, testidx = load_split_indices(os.path.join(args.data_dir, args.index_file))
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    labels_all = load_labels_array(os.path.join(args.data_dir, args.label_file))

    effective_drop_prefix = (
        (args.causal_k > 1)
        if args.drop_incomplete_train_prefix is None
        else bool(args.drop_incomplete_train_prefix)
    )
    is_causal_mode = (
        args.causal_k > 1
        or args.kernel_type != "identity"
        or effective_drop_prefix
    )

    summary: Dict[str, Any] = {
        "split_protocol": "contiguous_guard",
        "splits": {
            "train": int(len(tr_idx)),
            "val": int(len(va_idx)),
            "test": int(len(te_idx)),
        },
        "epochs": args.epochs,
        "seed": args.seed,
        "use_attention": args.use_attention,
        "min_select_epoch": int(args.min_select_epoch),
        "artifacts": {},
    }

    if args.modality in ("wifi", "all"):
        resolved_inherent_w = resolve_inherent_wifi_window_s(
            args.wifi_file, args.inherent_wifi_window_s
        )
        tr_idx_wifi = filter_causal_train_indices(
            tr_idx,
            causal_window_k=args.causal_k,
            drop_incomplete_train_prefix=effective_drop_prefix,
            max_k_ref=args.max_k_ref,
        )
        overlap_report = assert_causal_splits_disjoint(
            tr_idx_wifi,
            va_idx,
            te_idx,
            causal_window_k=args.causal_k,
            inherent_wifi_window_s=resolved_inherent_w,
            split_protocol="contiguous_guard",
        )
        wifi_all = load_wifi_array(os.path.join(args.data_dir, args.wifi_file))
        wifi_ckpt = out_dir / args.wifi_ckpt_name

        wifi_meta: Dict[str, Any] = {
            "modality": "wifi",
            "wifi_file": str(args.wifi_file),
            "lr": args.wifi_lr,
            "seed": int(args.seed),
            "use_attention": bool(args.use_attention),
            "causal_k": int(args.causal_k),
            "kernel_type": str(args.kernel_type),
            "exp_tau": float(args.exp_tau) if args.kernel_type == "fixed_trunc_exp" else None,
            "max_k_ref": int(args.max_k_ref),
            "drop_incomplete_train_prefix": bool(effective_drop_prefix),
            "inherent_wifi_window_s": int(resolved_inherent_w),
            "kernel_nonneg_output": bool(args.kernel_nonneg_output),
            "kernel_weight_decay": float(args.kernel_weight_decay),
            "kernel_init_mode": str(args.kernel_init_mode),
            "dw_hidden_channels": int(args.dw_hidden_channels),
            "train_indices_count": int(len(tr_idx_wifi)),
            "val_indices_count": int(len(va_idx)),
            "test_indices_count": int(len(te_idx)),
            "train_indices_sha256": compute_indices_sha256(tr_idx_wifi),
            "val_indices_sha256": compute_indices_sha256(va_idx),
            "test_indices_sha256": compute_indices_sha256(te_idx),
            "cross_split_overlap_check": overlap_report,
        }

        if is_causal_mode:
            kernel = CausalTemporalKernel(
                causal_k=args.causal_k,
                kernel_type=args.kernel_type,
                exp_tau=args.exp_tau,
                init_mode=args.kernel_init_mode,
                nonneg_output=args.kernel_nonneg_output,
                dw_hidden_channels=args.dw_hidden_channels,
            )
            lenet = DetectionLeNet(output_size=5, use_attention=args.use_attention)
            wifi_model: nn.Module = CausalWifiNet(causal_kernel=kernel, lenet=lenet)
            ds_tr = CausalWifiDataset(wifi_all, labels_all, tr_idx_wifi, causal_window_k=args.causal_k)
            ds_va = CausalWifiDataset(wifi_all, labels_all, va_idx, causal_window_k=args.causal_k)
            ds_te = CausalWifiDataset(wifi_all, labels_all, te_idx, causal_window_k=args.causal_k)
            res = train_single_unimodal(
                model=wifi_model,
                x_train=None,
                y_train=None,
                x_val=None,
                y_val=None,
                x_test=None,
                y_test=None,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.wifi_lr,
                device=device,
                ckpt_path=wifi_ckpt,
                metadata=wifi_meta,
                min_select_epoch=args.min_select_epoch,
                train_dataset=ds_tr,
                val_dataset=ds_va,
                test_dataset=ds_te,
                kernel_weight_decay=args.kernel_weight_decay,
            )
            summary["splits"]["wifi_train_effective"] = int(len(tr_idx_wifi))
        else:
            wifi_model = DetectionLeNet(output_size=5, use_attention=args.use_attention)
            res = train_single_unimodal(
                model=wifi_model,
                x_train=wifi_all[tr_idx_wifi],
                y_train=labels_all[tr_idx_wifi],
                x_val=wifi_all[va_idx],
                y_val=labels_all[va_idx],
                x_test=wifi_all[te_idx],
                y_test=labels_all[te_idx],
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.wifi_lr,
                device=device,
                ckpt_path=wifi_ckpt,
                metadata=wifi_meta,
                min_select_epoch=args.min_select_epoch,
            )
        summary["artifacts"]["wifi"] = res

    if args.modality in ("video", "all"):
        img_data_dir = os.path.join(args.data_dir, args.img_dir)
        summary["artifacts"]["video"] = {}
        for cam_id in args.cameras:
            full_video = reconstruct_full_video(
                img_data_dir=img_data_dir,
                video_prefix=args.video_prefix,
                video_idx=cam_id,
                trainidx=trainidx,
                testidx=testidx,
            )
            cam_labels = labels_all[:, cam_id - 1 : cam_id]
            lr = args.video_lr if args.video_lr is not None else DEFAULT_VIDEO_LR.get(cam_id, 8e-4)
            video_model = DetectionResNet34(
                output_size=1,
                use_attention=args.use_attention,
            )
            video_ckpt = out_dir / f"video_resnet_v{cam_id}_proto_b.pth"
            res = train_single_unimodal(
                model=video_model,
                x_train=full_video[tr_idx],
                y_train=cam_labels[tr_idx],
                x_val=full_video[va_idx],
                y_val=cam_labels[va_idx],
                x_test=full_video[te_idx],
                y_test=cam_labels[te_idx],
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=lr,
                device=device,
                ckpt_path=video_ckpt,
                metadata={
                    "modality": "video",
                    "camera_id": cam_id,
                    "lr": lr,
                    "seed": args.seed,
                },
                min_select_epoch=args.min_select_epoch,
            )
            summary["artifacts"]["video"][f"v{cam_id}"] = res

    json_path = Path(args.output_json) if args.output_json else (out_dir / "pretrain_summary.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()