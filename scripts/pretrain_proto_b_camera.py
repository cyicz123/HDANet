"""Standalone Protocol B (contiguous_guard) camera pretraining script for Route 2.

Trains DetectionResNet34 for any requested ADCA camera ID(s) (e.g. V1, V2 for cross-zone
blind pairs ``[4, 5]`` or ``[2, 3]``) strictly inside Protocol B ``train=1216``.
Outer Protocol B ``val`` and ``test`` labels/frames are NEVER read or used for model selection
or reporting inside this script.

Checkpoint selection modes (``--select-mode``):
- ``internal_val`` (default): carves a contiguous internal validation tail (plus optional
  temporal guard) strictly from ``train=1216``.
- ``last_epoch``: saves weights from the final configured training epoch.

Saved checkpoints contain ONLY plain Python primitives and tensor ``state_dict`` so
``torch.load(..., weights_only=True)`` always succeeds cleanly.
"""

from __future__ import annotations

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
    BLOCK_SIZE,
    get_protocol_b_splits,
    load_split_indices,
    reconstruct_full_video,
)
from src.data.label_budget_datamodule import load_raw_gt_counts
from src.models.components.detection_resnet import DetectionResNet34

DEFAULT_CAMERA_LR: Dict[int, float] = {1: 9e-4, 2: 9e-4, 3: 8e-4, 4: 7e-4, 5: 1e-3}
VALID_SELECT_MODES: Tuple[str, ...] = ("internal_val", "last_epoch")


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


def split_internal_train_val(
    num_samples: int,
    internal_val_frac: float = 0.15,
    guard_size: int = BLOCK_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carve ``(internal_train, internal_guard, internal_val)`` strictly from outer train positions."""
    n = int(num_samples)
    if n < 2:
        raise ValueError(f"internal_val requires at least 2 training samples, got {n}.")
    frac = float(internal_val_frac)
    if not (0.0 < frac < 0.5):
        raise ValueError(f"internal_val_frac must be in (0, 0.5), got {internal_val_frac!r}.")

    n_val = max(1, int(round(n * frac)))
    n_val = min(n_val, n - 1)
    # Apply temporal guard only when outer train is large enough to preserve substantial train+val.
    eff_guard = int(guard_size) if (guard_size > 0 and n >= 3 * int(guard_size) + n_val) else 0
    val_start = n - n_val
    train_end = val_start - eff_guard
    if train_end < 1:
        eff_guard = 0
        train_end = val_start

    tr_sub = np.arange(0, train_end, dtype=np.int64)
    guard_sub = np.arange(train_end, val_start, dtype=np.int64)
    va_sub = np.arange(val_start, n, dtype=np.int64)
    return tr_sub, guard_sub, va_sub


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
        "num_samples": int(len(targets)),
    }


def pretrain_single_camera(
    cam_id: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: Path,
    epochs: int = 500,
    batch_size: int = 128,
    lr: Optional[float] = None,
    seed: int = 42,
    use_attention: bool = True,
    min_select_epoch: int = 20,
    select_mode: str = "internal_val",
    internal_val_frac: float = 0.15,
    internal_guard_size: int = BLOCK_SIZE,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train one DetectionResNet34 strictly on outer Protocol B ``train`` (never touches outer val/test)."""
    if cam_id < 1 or cam_id > 5:
        raise ValueError(f"Camera ID must be in 1..5, got {cam_id}.")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if select_mode not in VALID_SELECT_MODES:
        raise ValueError(
            f"Invalid select_mode={select_mode!r}. Expected one of {VALID_SELECT_MODES}."
        )
    if len(x_train) != len(y_train):
        raise ValueError(
            f"x_train and y_train length mismatch: {len(x_train)} vs {len(y_train)}."
        )

    setup_deterministic_seed(int(seed))
    run_device = device if device is not None else torch.device("cpu")
    eff_lr = float(DEFAULT_CAMERA_LR.get(cam_id, 8e-4) if lr is None else lr)
    eff_min_select = min(max(1, int(min_select_epoch)), int(epochs))

    if select_mode == "internal_val":
        tr_sub, guard_sub, va_sub = split_internal_train_val(
            len(x_train),
            internal_val_frac=internal_val_frac,
            guard_size=internal_guard_size,
        )
        fit_x, fit_y = x_train[tr_sub], y_train[tr_sub]
        ival_x, ival_y = x_train[va_sub], y_train[va_sub]
        internal_val_loader: Optional[DataLoader[Any]] = DataLoader(
            TensorDataset(torch.from_numpy(ival_x).float(), torch.from_numpy(ival_y).float()),
            batch_size=int(batch_size),
            shuffle=False,
        )
        internal_splits = {
            "internal_train": int(len(tr_sub)),
            "internal_guard": int(len(guard_sub)),
            "internal_val": int(len(va_sub)),
        }
    else:
        fit_x, fit_y = x_train, y_train
        internal_val_loader = None
        internal_splits = {
            "internal_train": int(len(x_train)),
            "internal_guard": 0,
            "internal_val": 0,
        }

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(int(seed))
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(fit_x).float(), torch.from_numpy(fit_y).float()),
        batch_size=int(batch_size),
        shuffle=True,
        generator=shuffle_gen,
    )

    model = DetectionResNet34(output_size=1, use_attention=bool(use_attention)).to(run_device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=eff_lr)

    best_ival_mae = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_ival_metrics: Optional[Dict[str, Any]] = None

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

        if select_mode == "internal_val" and internal_val_loader is not None:
            ival_metrics = evaluate_camera(model, internal_val_loader, run_device)
            if epoch >= eff_min_select and ival_metrics["mae"] < best_ival_mae:
                best_ival_mae = ival_metrics["mae"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ival_metrics = copy.deepcopy(ival_metrics)

    if select_mode == "last_epoch":
        best_epoch = int(epochs)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"Failed to select a best checkpoint for camera V{cam_id}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"video_resnet_v{cam_id}_proto_b.pth"
    # Pure Python primitives + tensor state_dict only -> weights_only=True guaranteed!
    payload: Dict[str, Any] = {
        "model": best_state,
        "epoch": int(best_epoch),
        "metrics": {"internal_val": best_ival_metrics} if best_ival_metrics is not None else {},
        "split_protocol": "contiguous_guard",
        "modality": "video",
        "camera_id": int(cam_id),
        "lr": float(eff_lr),
        "seed": int(seed),
        "use_attention": bool(use_attention),
        "select_mode": str(select_mode),
        "internal_splits": internal_splits,
        "outer_val_test_touched": False,
        "min_select_epoch": int(min_select_epoch),
        "effective_min_select_epoch": int(eff_min_select),
    }
    torch.save(payload, ckpt_path)

    return {
        "ckpt_path": str(ckpt_path),
        "camera_id": int(cam_id),
        "best_epoch": int(best_epoch),
        "lr": float(eff_lr),
        "seed": int(seed),
        "select_mode": str(select_mode),
        "internal_splits": internal_splits,
        "internal_val_metrics": best_ival_metrics,
        "outer_val_test_touched": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pretrain Protocol B (contiguous_guard) DetectionResNet34 strictly inside "
            "outer train=1216 (outer val/test are never read or used)."
        )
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
    parser.add_argument("--select-mode", choices=list(VALID_SELECT_MODES), default="internal_val")
    parser.add_argument("--internal-val-frac", type=float, default=0.15)
    parser.add_argument("--internal-guard-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--min-select-epoch", type=int, default=20)
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainidx, testidx = load_split_indices(os.path.join(args.data_dir, args.index_file))
    tr_idx, _, _ = get_protocol_b_splits()
    raw_gt = load_raw_gt_counts(os.path.join(args.data_dir, args.label_file))
    img_data_dir = os.path.join(args.data_dir, args.img_dir)

    summary: Dict[str, Any] = {
        "split_protocol": "contiguous_guard",
        "outer_train_samples": int(len(tr_idx)),
        "outer_val_test_touched": False,
        "cameras": [int(c) for c in args.cameras],
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "select_mode": str(args.select_mode),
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
        # Strictly outer train split and single-camera ground-truth label column only!
        cam_train_labels = raw_gt[tr_idx, int(cam_id) - 1 : int(cam_id)].astype(np.float32)
        if not np.all(np.isfinite(cam_train_labels)):
            raise ValueError(f"Non-finite training label detected for camera V{int(cam_id)}.")
        res = pretrain_single_camera(
            cam_id=int(cam_id),
            x_train=full_video[tr_idx],
            y_train=cam_train_labels,
            output_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            use_attention=args.use_attention,
            min_select_epoch=args.min_select_epoch,
            select_mode=args.select_mode,
            internal_val_frac=args.internal_val_frac,
            internal_guard_size=args.internal_guard_size,
            device=device,
        )
        summary["artifacts"][f"v{int(cam_id)}"] = res

    json_path = Path(args.output_json) if args.output_json else (out_dir / "pretrain_cameras_summary.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
