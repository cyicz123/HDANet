"""Standalone Protocol B (contiguous_guard) camera pretraining script for Route 2.

Trains DetectionResNet34 for any requested ADCA camera ID(s) (e.g. V1, V2 for cross-zone
blind pairs ``[4, 5]`` or ``[2, 3]``) strictly on Protocol B ``train=1216`` with validation
selection strictly on Protocol B ``val=228`` (never touching author Protocol A weights or
other cameras' labels). Saves checkpoints compatible with ``src.models.components.pretrained_utils``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    reconstruct_full_video,
)
from src.models.components.detection_resnet import DetectionResNet34

DEFAULT_CAMERA_LR: Dict[int, float] = {1: 9e-4, 2: 9e-4, 3: 8e-4, 4: 7e-4, 5: 1e-3}


def setup_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically (never calls torch.seed())."""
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
def evaluate_camera(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for bx, by in loader:
        out = model(bx.to(device)).detach().cpu().numpy()
        preds_list.append(out)
        targets_list.append(by.numpy())
    preds = np.concatenate(preds_list, axis=0).astype(np.float64)
    targets = np.concatenate(targets_list, axis=0).astype(np.float64)
    diff = preds - targets
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    return {
        "loss": mse,
        "mae": mae,
        "mse": mse,
        "total_mae": mae,
        "total_mse": mse,
        "num_samples": int(len(targets)),
    }


def pretrain_single_camera(
    cam_id: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    epochs: int = 500,
    batch_size: int = 128,
    lr: Optional[float] = None,
    seed: int = 42,
    use_attention: bool = True,
    min_select_epoch: int = 20,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train one DetectionResNet34 strictly on Protocol B train and select strictly on val."""
    if cam_id < 1 or cam_id > 5:
        raise ValueError(f"Camera ID must be in 1..5, got {cam_id}.")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")

    setup_deterministic_seed(int(seed))
    run_device = device if device is not None else torch.device("cpu")
    eff_lr = float(DEFAULT_CAMERA_LR.get(cam_id, 8e-4) if lr is None else lr)
    eff_min_select = min(max(1, int(min_select_epoch)), int(epochs))

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(int(seed))
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float()),
        batch_size=int(batch_size),
        shuffle=True,
        generator=shuffle_gen,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).float()),
        batch_size=int(batch_size),
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test).float(), torch.from_numpy(y_test).float()),
        batch_size=int(batch_size),
        shuffle=False,
    )

    model = DetectionResNet34(output_size=1, use_attention=bool(use_attention)).to(run_device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=eff_lr)

    best_val_mae = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_metrics: Dict[str, Any] = {}

    for epoch in range(1, int(epochs) + 1):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(run_device)
            by = by.to(run_device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate_camera(model, val_loader, run_device)
        if epoch >= eff_min_select and val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = copy.deepcopy(val_metrics)

    if best_state is None:
        raise RuntimeError(f"Failed to select a best checkpoint for camera V{cam_id}.")

    model.load_state_dict(best_state, strict=True)
    test_metrics = evaluate_camera(model, test_loader, run_device)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"video_resnet_v{cam_id}_proto_b.pth"
    payload: Dict[str, Any] = {
        "model": best_state,
        "epoch": int(best_epoch),
        "metrics": {"val": best_val_metrics, "test": test_metrics},
        "split_protocol": "contiguous_guard",
        "modality": "video",
        "camera_id": int(cam_id),
        "lr": eff_lr,
        "seed": int(seed),
        "use_attention": bool(use_attention),
        "min_select_epoch": int(min_select_epoch),
        "effective_min_select_epoch": int(eff_min_select),
    }
    torch.save(payload, ckpt_path)

    return {
        "ckpt_path": str(ckpt_path),
        "camera_id": int(cam_id),
        "best_epoch": int(best_epoch),
        "lr": eff_lr,
        "seed": int(seed),
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain Protocol B (contiguous_guard) DetectionResNet34 for selected camera(s)."
    )
    parser.add_argument("--cameras", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--data-dir", type=str, default="data/adca")
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--img-dir", type=str, default="imgdata")
    parser.add_argument("--video-prefix", type=str, default="crop")
    parser.add_argument("--output-dir", type=str, default="logs/pretrain_proto_b")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-select-epoch", type=int, default=20)
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainidx, testidx = load_split_indices(os.path.join(args.data_dir, args.index_file))
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    labels_all = load_labels_array(os.path.join(args.data_dir, args.label_file))
    img_data_dir = os.path.join(args.data_dir, args.img_dir)

    summary: Dict[str, Any] = {
        "split_protocol": "contiguous_guard",
        "splits": {"train": int(len(tr_idx)), "val": int(len(va_idx)), "test": int(len(te_idx))},
        "cameras": [int(c) for c in args.cameras],
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "artifacts": {},
    }

    for cam_id in args.cameras:
        full_video = reconstruct_full_video(
            img_data_dir=img_data_dir,
            video_prefix=args.video_prefix,
            video_idx=int(cam_id),
            trainidx=trainidx,
            testidx=testidx,
        )
        # Strictly single-camera ground-truth label column (1-based -> 0-based).
        cam_labels = labels_all[:, int(cam_id) - 1 : int(cam_id)]
        res = pretrain_single_camera(
            cam_id=int(cam_id),
            x_train=full_video[tr_idx],
            y_train=cam_labels[tr_idx],
            x_val=full_video[va_idx],
            y_val=cam_labels[va_idx],
            x_test=full_video[te_idx],
            y_test=cam_labels[te_idx],
            output_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            use_attention=args.use_attention,
            min_select_epoch=args.min_select_epoch,
            device=device,
        )
        summary["artifacts"][f"v{int(cam_id)}"] = res

    json_path = Path(args.output_json) if args.output_json else (out_dir / "pretrain_cameras_summary.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
