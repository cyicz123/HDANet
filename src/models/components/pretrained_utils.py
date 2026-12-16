import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34


def unpack_checkpoint_state_dict(ckpt: Any, ckpt_path: str = "<in-memory>") -> Dict[str, torch.Tensor]:
    """Extract a state_dict from a raw checkpoint object."""
    if isinstance(ckpt, nn.Module):
        return ckpt.state_dict()
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            inner = ckpt["model"]
            if isinstance(inner, nn.Module):
                return inner.state_dict()
            if isinstance(inner, dict):
                return inner
            raise RuntimeError(f"Unsupported 'model' entry type in {ckpt_path}: {type(inner)}")
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
        return ckpt
    raise RuntimeError(f"Unsupported checkpoint type at {ckpt_path}: {type(ckpt)}")


def load_pretrained_state_dict(
    module: nn.Module,
    ckpt_path: str,
    required_prefixes: Optional[Sequence[str]] = None,
    drop_keys: Sequence[str] = (),
) -> Tuple[List[str], List[str]]:
    """Load pretrained weights with strict path, shape, and required-prefix checks.

    Args:
        module: Target PyTorch module.
        ckpt_path: Path to checkpoint file.
        required_prefixes: Key prefixes that must exist in ``module`` and have zero missing keys.
        drop_keys: Keys to exclude from the loaded state dict before applying.

    Returns:
        Tuple of ``(missing_keys, unexpected_keys)`` returned by ``load_state_dict``.
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = unpack_checkpoint_state_dict(ckpt, ckpt_path=ckpt_path)

    drop_set = set(drop_keys)
    sd = {k: v for k, v in raw_sd.items() if k not in drop_set}

    module_sd = module.state_dict()
    shape_mismatches = []
    for k, v in sd.items():
        if k in module_sd:
            expected_shape = tuple(module_sd[k].shape)
            actual_shape = tuple(v.shape) if hasattr(v, "shape") else None
            if actual_shape != expected_shape:
                shape_mismatches.append(f"{k}: checkpoint {actual_shape} != module {expected_shape}")

    if shape_mismatches:
        raise RuntimeError(
            f"Shape mismatch when loading pretrained weights from {ckpt_path}: "
            + "; ".join(shape_mismatches)
        )

    missing_keys, unexpected_keys = module.load_state_dict(sd, strict=False)

    if required_prefixes:
        empty_prefixes = [p for p in required_prefixes if not any(k.startswith(p) for k in module_sd)]
        if empty_prefixes:
            raise RuntimeError(
                f"Required prefixes {empty_prefixes} do not match any keys in module {module.__class__.__name__}"
            )
        missing_required = [
            k for k in missing_keys if any(k.startswith(prefix) for prefix in required_prefixes)
        ]
        if missing_required:
            raise RuntimeError(
                f"Missing required pretrained keys from {ckpt_path} "
                f"(prefixes={tuple(required_prefixes)}): {missing_required}"
            )

    return list(missing_keys), list(unexpected_keys)


def freeze_module(module: nn.Module) -> None:
    """Freeze all parameters in a module and lock it into eval mode."""
    for param in module.parameters():
        param.requires_grad = False
    module.eval()


def load_wifi_backbone(
    wifi_config: Dict[str, Any],
    log: Optional[Any] = None,
) -> Tuple[DetectionLeNet, bool]:
    """Instantiate DetectionLeNet, load optional pretrained weights, and freeze if configured."""
    use_attention = bool(wifi_config.get("use_attention", True))
    output_size = int(wifi_config.get("output_size", 5))
    lenet = DetectionLeNet(output_size=output_size, use_attention=use_attention)

    wifi_pretrained = wifi_config.get("pretrained_path")
    if wifi_pretrained:
        if log is not None:
            log.info(f"Loading pretrained WiFi backbone from: {wifi_pretrained}")
        load_pretrained_state_dict(
            lenet,
            wifi_pretrained,
            required_prefixes=("lenet.",),
        )
        if log is not None:
            log.info("WiFi pretrained weights loaded successfully.")

    freeze = bool(wifi_config.get("freeze", True))
    if freeze:
        freeze_module(lenet)

    return lenet, freeze


def _resolve_video_ckpt_path(pretrained_list: Sequence[str], video_idx: int) -> str:
    """Find the checkpoint path matching ``video_idx`` in ``pretrained_list``."""
    for path in pretrained_list:
        if f"resnet_v{video_idx}" in os.path.basename(path):
            return path
    for path in pretrained_list:
        if f"resnet_v{video_idx}" in path:
            return path
    raise FileNotFoundError(
        f"No pretrained video checkpoint configured for camera index {video_idx} in {list(pretrained_list)}"
    )


def load_video_backbones(
    video_config: Dict[str, Any],
    fusion_video_scheme: int,
    video_list: Sequence[int],
    log: Optional[Any] = None,
) -> Tuple[nn.ModuleList, bool]:
    """Instantiate per-camera DetectionResNet34 backbones, load pretrained weights, and freeze if configured."""
    pretrained_list = video_config.get("pretrained_list")
    if not pretrained_list:
        raise ValueError("No pretrained video models provided.")

    use_attention = bool(video_config.get("use_attention", True))
    use_pretrained = bool(video_config.get("use_pretrained", True))
    freeze = bool(video_config.get("freeze", True))
    required_prefixes = ("features.", "tse.") if use_attention else ("features.",)

    resnet_models = nn.ModuleList()
    for i in range(fusion_video_scheme):
        video_idx = int(video_list[i])
        pretrained_path = _resolve_video_ckpt_path(pretrained_list, video_idx)

        resnet = DetectionResNet34(
            output_size=1,
            use_attention=use_attention,
            use_pretrained=use_pretrained,
        )
        if log is not None:
            log.info(f"Loading pretrained video model for video {video_idx} from: {pretrained_path}")
        load_pretrained_state_dict(
            resnet,
            pretrained_path,
            required_prefixes=required_prefixes,
        )
        if log is not None:
            log.info(f"Video {video_idx} pretrained weights loaded successfully.")

        if freeze:
            freeze_module(resnet)
        resnet_models.append(resnet)

    return resnet_models, freeze