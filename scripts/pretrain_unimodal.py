import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rootutils
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.fusion_datamodule import (
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
    reconstruct_full_video,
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
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    ckpt_path: Path,
    metadata: Dict[str, Any],
    min_select_epoch: int = 20,
) -> Dict[str, Any]:
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).float()),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float()),
        batch_size=batch_size,
        shuffle=False,
    )

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": best_state,
        "epoch": best_epoch,
        "metrics": {
            "val": best_val_metrics,
            "test": test_metrics,
        },
        "split_protocol": "contiguous_guard",
        "min_select_epoch": int(min_select_epoch),
        "effective_min_select_epoch": int(effective_min_select_epoch),
        **metadata,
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
        "--wifi-file", type=str, default="des_maps_wifi_fz15_sigma2_bs1_sw60.mat"
    )
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--img-dir", type=str, default="imgdata")
    parser.add_argument("--video-prefix", type=str, default="crop")
    parser.add_argument("--output-dir", type=str, default="logs/pretrain_proto_b")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--wifi-lr", type=float, default=1e-4)
    parser.add_argument("--video-lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-select-epoch", type=int, default=20)
    args = parser.parse_args()

    setup_seed(args.seed)
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainidx, testidx = load_split_indices(os.path.join(args.data_dir, args.index_file))
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    labels_all = load_labels_array(os.path.join(args.data_dir, args.label_file))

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
        wifi_all = load_wifi_array(os.path.join(args.data_dir, args.wifi_file))
        wifi_model = DetectionLeNet(output_size=5, use_attention=args.use_attention)
        wifi_ckpt = out_dir / "wifi_lenet_sa_proto_b.pth"
        res = train_single_unimodal(
            model=wifi_model,
            x_train=wifi_all[tr_idx],
            y_train=labels_all[tr_idx],
            x_val=wifi_all[va_idx],
            y_val=labels_all[va_idx],
            x_test=wifi_all[te_idx],
            y_test=labels_all[te_idx],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.wifi_lr,
            device=device,
            ckpt_path=wifi_ckpt,
            metadata={"modality": "wifi", "lr": args.wifi_lr, "seed": args.seed},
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