"""Pure-PyTorch sensor corruption transforms with strict SEEN vs UNSEEN separation.

Empirical ADCA dataset note (verified against ``crop_video{1..5}_80x160_{train,test}.pt``):
    - dtype: ``float32``
    - shape per camera: ``(N, 3, 80, 160)`` (multi-camera tensors concatenate along dim=1)
    - value range: physical ``[0.0, 1.0]`` RGB (``x * 255`` matches uint8 values), NOT ImageNet-normalized.

Accordingly, ``DEFAULT_VIDEO_NORM_MODE = "none"`` performs an identity transform (with optional
clamping to ``[0, 1]``). ``"imagenet"`` and ``"unit255"`` modes are also supported so all visual
corruptions and quality cues can always execute in physical ``[0, 1]`` RGB space.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_VIDEO_NORM_MODE: str = "none"
VALID_NORM_MODES: Tuple[str, ...] = ("none", "imagenet", "unit255")

# Strict allowlist separation: training may ONLY draw from SEEN_TRAIN_CORRUPTION_NAMES.
SEEN_TRAIN_CORRUPTION_NAMES = frozenset({"cutout", "gauss_noise", "wifi_synth_degrade"})
SEEN_TRAIN_VISUAL_OPS: Tuple[str, ...] = ("cutout", "gauss_noise")

UNSEEN_TEST_CORRUPTION_NAMES = frozenset(
    {
        "unseen_lowlight",
        "unseen_motion_blur",
        "unseen_blackout",
        "unseen_freeze_lag30",
        "unseen_r1_rap4",
        "unseen_r1_rap6",
        "unseen_r1_rap10",
    }
)

# Canonical evaluation severity sweeps (used by eval_r1_degradation_grid.py and tests)
CUTOUT_SWEEP_FRACS: Tuple[float, ...] = (0.0, 0.20, 0.35, 0.50, 0.65)
LOWLIGHT_SWEEP_GAMMAS: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
MOTION_BLUR_SWEEP_KERNELS: Tuple[int, ...] = (1, 5, 11, 17, 23)


def _make_generator(
    device: torch.device,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = None,
) -> torch.Generator:
    """Return a deterministic torch.Generator on the target device.

    When both ``generator`` and ``seed`` are ``None``, derives a local seed from the
    currently seeded global PyTorch RNG without ever calling ``torch.seed()``.
    """
    if generator is not None:
        return generator
    gen_device = device if device.type in ("cpu", "cuda") else torch.device("cpu")
    gen = torch.Generator(device=gen_device)
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        derived_seed = int(torch.randint(0, 2**31 - 1, (1,), device="cpu").item())
        gen.manual_seed(derived_seed)
    return gen


def _rand_on(
    shape: Sequence[int],
    gen: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample uniform [0, 1) tensor respecting generator device compatibility."""
    if gen.device.type == device.type:
        return torch.rand(tuple(shape), generator=gen, device=device, dtype=dtype)
    return torch.rand(tuple(shape), generator=gen, device=gen.device, dtype=dtype).to(device)


def _randn_on(
    shape: Sequence[int],
    gen: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample standard normal tensor respecting generator device compatibility."""
    if gen.device.type == device.type:
        return torch.randn(tuple(shape), generator=gen, device=device, dtype=dtype)
    return torch.randn(tuple(shape), generator=gen, device=gen.device, dtype=dtype).to(device)


def _randint_scalar(low: int, high: int, gen: torch.Generator) -> int:
    """Sample an integer in [low, high) deterministically via ``gen``."""
    if high <= low:
        return int(low)
    return int(torch.randint(low, high, (1,), generator=gen, device=gen.device).item())


def _rand_uniform_scalar(low: float, high: float, gen: torch.Generator) -> float:
    """Sample a float uniformly in [low, high] deterministically via ``gen``."""
    if high <= low:
        return float(low)
    u = float(torch.rand((1,), generator=gen, device=gen.device).item())
    return float(low + (high - low) * u)


def _expand_channel_stats(
    x: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand 3-channel RGB stats to match ``(B, 3*K, H, W)`` or ``(3*K, H, W)`` tensors."""
    if x.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D video tensor, got shape {tuple(x.shape)}")
    ch_dim = 0 if x.ndim == 3 else 1
    num_ch = x.shape[ch_dim]
    if num_ch % 3 != 0:
        raise ValueError(f"Expected channel count divisible by 3, got {num_ch}")
    num_cams = num_ch // 3
    mean_t = torch.tensor(list(mean) * num_cams, device=x.device, dtype=x.dtype)
    std_t = torch.tensor(list(std) * num_cams, device=x.device, dtype=x.dtype)
    view_shape = (num_ch, 1, 1) if x.ndim == 3 else (1, num_ch, 1, 1)
    return mean_t.view(view_shape), std_t.view(view_shape)


def to_rgb01(
    x: torch.Tensor,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    clamp: bool = True,
) -> torch.Tensor:
    """Convert a dataset video tensor to physical ``[0, 1]`` RGB space."""
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected one of {VALID_NORM_MODES}")
    if norm_mode == "none":
        out = x.clone()
    elif norm_mode == "unit255":
        out = x / 255.0
    else:
        mean_t, std_t = _expand_channel_stats(x, mean, std)
        out = x * std_t + mean_t
    return torch.clamp(out, 0.0, 1.0) if clamp else out


def from_rgb01(
    x_rgb: torch.Tensor,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    clamp_input: bool = True,
) -> torch.Tensor:
    """Convert a physical ``[0, 1]`` RGB tensor back into dataset/backbone input space."""
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}; expected one of {VALID_NORM_MODES}")
    rgb = torch.clamp(x_rgb, 0.0, 1.0) if clamp_input else x_rgb
    if norm_mode == "none":
        return rgb.clone()
    if norm_mode == "unit255":
        return rgb * 255.0
    mean_t, std_t = _expand_channel_stats(rgb, mean, std)
    return (rgb - mean_t) / std_t


def _resolve_camera_slots(num_cams: int, camera_slots: Optional[Sequence[int]]) -> List[int]:
    """Resolve and validate 0-based camera slot indices."""
    if camera_slots is None:
        return list(range(num_cams))
    slots = [int(s) for s in camera_slots]
    for s in slots:
        if s < 0 or s >= num_cams:
            raise ValueError(f"camera_slot {s} out of range for num_cams={num_cams}")
    return slots


def _compute_rect_hw(
    height: int,
    width: int,
    area_frac: float,
    gen: Optional[torch.Generator] = None,
) -> Tuple[int, int]:
    """Compute rectangle ``(rect_h, rect_w)`` fitting in ``(height, width)`` near ``area_frac``."""
    area_frac = max(0.0, min(1.0, float(area_frac)))
    if area_frac <= 0.0:
        return 0, 0
    if area_frac >= 1.0:
        return height, width
    target_area = area_frac * height * width
    if gen is None:
        scale = math.sqrt(area_frac)
        rect_h = max(1, min(height, int(round(height * scale))))
        rect_w = max(1, min(width, int(round(target_area / rect_h))))
        return rect_h, rect_w

    aspect_base = width / max(float(height), 1.0)
    log_jitter = _rand_uniform_scalar(-0.35, 0.35, gen)
    aspect = aspect_base * math.exp(log_jitter)

    # Bound height so both rect_h <= height and rect_w ~= target_area / rect_h <= width
    h_min = max(1, int(math.ceil(target_area / max(width, 1))))
    h_max = height
    if h_min >= h_max:
        rect_h = h_max
    else:
        raw_h = math.sqrt(target_area / max(aspect, 1e-6))
        rect_h = max(h_min, min(h_max, int(round(raw_h))))
    rect_w = max(1, min(width, int(round(target_area / max(rect_h, 1)))))
    return rect_h, rect_w


def _apply_cutout_frame(
    frame_rgb: torch.Tensor,
    gen: torch.Generator,
    area_min: float = 0.20,
    area_max: float = 0.65,
    fill_mode: str = "random",
) -> torch.Tensor:
    """Apply a random rectangular zero or mean-gray cutout to a ``(3, H, W)`` RGB frame."""
    _, height, width = frame_rgb.shape
    area_frac = _rand_uniform_scalar(area_min, area_max, gen)
    rect_h, rect_w = _compute_rect_hw(height, width, area_frac, gen=gen)
    if rect_h <= 0 or rect_w <= 0:
        return frame_rgb

    top = _randint_scalar(0, height - rect_h + 1, gen)
    left = _randint_scalar(0, width - rect_w + 1, gen)

    if fill_mode == "random":
        use_mean_gray = _randint_scalar(0, 2, gen) == 1
    elif fill_mode == "mean_gray":
        use_mean_gray = True
    elif fill_mode == "zero":
        use_mean_gray = False
    else:
        raise ValueError(f"Unsupported cutout fill_mode={fill_mode!r}")

    out = frame_rgb.clone()
    if use_mean_gray:
        fill_val = float(frame_rgb.mean().item())
        out[:, top : top + rect_h, left : left + rect_w] = fill_val
    else:
        out[:, top : top + rect_h, left : left + rect_w] = 0.0
    return torch.clamp(out, 0.0, 1.0)


def _apply_gauss_noise_frame(
    frame_rgb: torch.Tensor,
    gen: torch.Generator,
    std_min: float = 0.10,
    std_max: float = 0.35,
) -> torch.Tensor:
    """Add i.i.d. Gaussian noise in physical ``[0, 1]`` RGB space."""
    std = _rand_uniform_scalar(std_min, std_max, gen)
    noise = _randn_on(frame_rgb.shape, gen, frame_rgb.device, frame_rgb.dtype) * std
    return torch.clamp(frame_rgb + noise, 0.0, 1.0)


def _validate_wifi_corruption_params(
    wifi_scale_min: float,
    wifi_scale_max: float,
    wifi_spatial_mask_prob: float,
) -> Tuple[float, float, float]:
    """Validate configurable synthetic WiFi degradation bounds."""
    s_min = float(wifi_scale_min)
    s_max = float(wifi_scale_max)
    mask_prob = float(wifi_spatial_mask_prob)
    if not (0.0 < s_min <= s_max):
        raise ValueError(
            f"Expected 0 < wifi_scale_min <= wifi_scale_max, got ({s_min}, {s_max})."
        )
    if not (0.0 <= mask_prob <= 1.0):
        raise ValueError(
            f"Expected 0 <= wifi_spatial_mask_prob <= 1, got {mask_prob}."
        )
    return s_min, s_max, mask_prob


def _apply_wifi_spatial_mask_sample(
    w_map: torch.Tensor,
    gen: torch.Generator,
    area_min: float = 0.15,
    area_max: float = 0.55,
) -> torch.Tensor:
    """Zero a random rectangular sub-block of one WiFi map to simulate missing sniffer coverage."""
    _, height, width = w_map.shape
    area_frac = _rand_uniform_scalar(area_min, area_max, gen)
    rect_h, rect_w = _compute_rect_hw(height, width, area_frac, gen=gen)
    if rect_h <= 0 or rect_w <= 0:
        return w_map
    top = _randint_scalar(0, height - rect_h + 1, gen)
    left = _randint_scalar(0, width - rect_w + 1, gen)
    out = w_map.clone()
    out[:, top : top + rect_h, left : left + rect_w] = 0.0
    return out


def _apply_wifi_synth_degrade_sample(
    w_map: torch.Tensor,
    gen: torch.Generator,
    scale_min: float = 0.25,
    scale_max: float = 0.85,
    noise_scale_min: float = 0.02,
    noise_scale_max: float = 0.15,
) -> torch.Tensor:
    """Apply synthetic spatial multiplicative attenuation + additive positive noise to one WiFi map."""
    _, height, width = w_map.shape
    global_scale = _rand_uniform_scalar(scale_min, scale_max, gen)

    # Build smooth low-frequency spatial attenuation grid upsampled to (H, W)
    coarse = _rand_on((1, 1, 4, 4), gen, w_map.device, w_map.dtype)
    spatial_mod = F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    spatial_mod = spatial_mod.squeeze(0)  # (1, H, W)
    # Blend global_scale with spatial variation while keeping factor strictly inside [scale_min, scale_max]
    atten = torch.clamp(global_scale * (0.75 + 0.50 * spatial_mod), min=scale_min, max=scale_max)

    degraded = w_map * atten
    noise_scale = _rand_uniform_scalar(noise_scale_min, noise_scale_max, gen)
    ref_amp = float(torch.clamp(w_map.abs().max(), min=1e-3).item())
    pos_noise = _randn_on(w_map.shape, gen, w_map.device, w_map.dtype).abs() * (noise_scale * ref_amp)
    return torch.clamp(degraded + pos_noise, min=0.0)


def apply_seen_wifi_corruption(
    w_map: torch.Tensor,
    gen: torch.Generator,
    *,
    wifi_scale_min: float = 0.25,
    wifi_scale_max: float = 0.85,
    wifi_spatial_mask_prob: float = 0.0,
    noise_scale_min: float = 0.02,
    noise_scale_max: float = 0.15,
    spatial_mask_area_range: Tuple[float, float] = (0.15, 0.55),
) -> torch.Tensor:
    """Apply SEEN-only synthetic WiFi corruption to a single ``(C, H, W)`` map.

    When ``wifi_spatial_mask_prob == 0.0`` (default), no additional RNG draws occur,
    preserving bit-exact parity with the baseline attenuation-only transform.
    """
    s_min, s_max, mask_prob = _validate_wifi_corruption_params(
        wifi_scale_min, wifi_scale_max, wifi_spatial_mask_prob
    )
    out = _apply_wifi_synth_degrade_sample(
        w_map,
        gen,
        scale_min=s_min,
        scale_max=s_max,
        noise_scale_min=noise_scale_min,
        noise_scale_max=noise_scale_max,
    )
    if mask_prob > 0.0 and _rand_uniform_scalar(0.0, 1.0, gen) < mask_prob:
        out = _apply_wifi_spatial_mask_sample(
            out,
            gen,
            area_min=float(spatial_mask_area_range[0]),
            area_max=float(spatial_mask_area_range[1]),
        )
    return out


def apply_train_corruption(
    wifi: torch.Tensor,
    video: torch.Tensor,
    *,
    corrupt_prob: float = 0.4,
    wifi_corrupt_prob: float = 0.25,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = None,
    cutout_area_range: Tuple[float, float] = (0.20, 0.65),
    noise_std_range: Tuple[float, float] = (0.10, 0.35),
    wifi_scale_range: Optional[Tuple[float, float]] = None,
    wifi_scale_min: float = 0.25,
    wifi_scale_max: float = 0.85,
    wifi_spatial_mask_prob: float = 0.0,
    return_metadata: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, Dict[str, List]],
]:
    """Apply SEEN-only training corruptions independently to visual and wireless branches.

    Allowed operations are strictly restricted to ``SEEN_TRAIN_CORRUPTION_NAMES``
    (``cutout``, ``gauss_noise``, ``wifi_synth_degrade``).
    """
    assert set(SEEN_TRAIN_VISUAL_OPS).issubset(SEEN_TRAIN_CORRUPTION_NAMES)
    assert "wifi_synth_degrade" in SEEN_TRAIN_CORRUPTION_NAMES

    if wifi_scale_range is not None:
        eff_wifi_scale_min, eff_wifi_scale_max = float(wifi_scale_range[0]), float(wifi_scale_range[1])
    else:
        eff_wifi_scale_min, eff_wifi_scale_max = float(wifi_scale_min), float(wifi_scale_max)
    eff_wifi_scale_min, eff_wifi_scale_max, eff_mask_prob = _validate_wifi_corruption_params(
        eff_wifi_scale_min, eff_wifi_scale_max, wifi_spatial_mask_prob
    )

    batch_size = int(wifi.shape[0])
    # Short-circuit without advancing any RNG when both corruption probabilities are zero.
    if corrupt_prob <= 0.0 and wifi_corrupt_prob <= 0.0:
        wifi_out = wifi.clone()
        video_out = video.clone()
        if return_metadata:
            return (
                wifi_out,
                video_out,
                {
                    "visual_ops": [None] * batch_size,
                    "visual_cams": [[] for _ in range(batch_size)],
                    "wifi_corrupted": [False] * batch_size,
                },
            )
        return wifi_out, video_out

    gen = _make_generator(video.device, generator=generator, seed=seed)

    wifi_out = wifi.clone()
    video_rgb = to_rgb01(video, norm_mode=norm_mode, clamp=True)

    num_cams = int(video_rgb.shape[1] // 3)
    vis_ops_used: List[Optional[str]] = []
    vis_cams_used: List[List[int]] = []
    wifi_corrupted: List[bool] = []

    for b in range(batch_size):
        # 1) Visual branch (independent of WiFi branch)
        if num_cams > 0 and _rand_uniform_scalar(0.0, 1.0, gen) < corrupt_prob:
            op_idx = _randint_scalar(0, len(SEEN_TRAIN_VISUAL_OPS), gen)
            op_name = SEEN_TRAIN_VISUAL_OPS[op_idx]
            assert op_name in SEEN_TRAIN_CORRUPTION_NAMES
            assert op_name not in UNSEEN_TEST_CORRUPTION_NAMES

            max_cams = min(2, num_cams)
            n_pick = _randint_scalar(1, max_cams + 1, gen)
            perm = torch.randperm(num_cams, generator=gen, device=gen.device)[:n_pick].tolist()
            for cam_slot in perm:
                c0 = cam_slot * 3
                c1 = c0 + 3
                frame = video_rgb[b, c0:c1]
                if op_name == "cutout":
                    video_rgb[b, c0:c1] = _apply_cutout_frame(
                        frame,
                        gen,
                        area_min=cutout_area_range[0],
                        area_max=cutout_area_range[1],
                        fill_mode="random",
                    )
                elif op_name == "gauss_noise":
                    video_rgb[b, c0:c1] = _apply_gauss_noise_frame(
                        frame,
                        gen,
                        std_min=noise_std_range[0],
                        std_max=noise_std_range[1],
                    )
                else:
                    raise RuntimeError(f"Disallowed visual training op: {op_name!r}")
            vis_ops_used.append(op_name)
            vis_cams_used.append(sorted(int(c) for c in perm))
        else:
            vis_ops_used.append(None)
            vis_cams_used.append([])

        # 2) WiFi branch (independent of visual branch)
        if _rand_uniform_scalar(0.0, 1.0, gen) < wifi_corrupt_prob:
            wifi_out[b] = apply_seen_wifi_corruption(
                wifi_out[b],
                gen,
                wifi_scale_min=eff_wifi_scale_min,
                wifi_scale_max=eff_wifi_scale_max,
                wifi_spatial_mask_prob=eff_mask_prob,
            )
            wifi_corrupted.append(True)
        else:
            wifi_corrupted.append(False)

    video_out = from_rgb01(video_rgb, norm_mode=norm_mode, clamp_input=True)
    if return_metadata:
        return (
            wifi_out,
            video_out,
            {
                "visual_ops": vis_ops_used,
                "visual_cams": vis_cams_used,
                "wifi_corrupted": wifi_corrupted,
            },
        )
    return wifi_out, video_out


def apply_val_seen_corruption(
    wifi: torch.Tensor,
    video: torch.Tensor,
    *,
    seed: int = 20261221,
    corrupt_prob: float = 0.5,
    wifi_corrupt_prob: float = 0.25,
    wifi_scale_min: float = 0.25,
    wifi_scale_max: float = 0.85,
    wifi_spatial_mask_prob: float = 0.0,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic SEEN-family validation corruption (never uses unseen test regimes)."""
    gen = generator if generator is not None else _make_generator(video.device, seed=seed)
    wifi_c, video_c = apply_train_corruption(
        wifi,
        video,
        corrupt_prob=corrupt_prob,
        wifi_corrupt_prob=wifi_corrupt_prob,
        wifi_scale_min=wifi_scale_min,
        wifi_scale_max=wifi_scale_max,
        wifi_spatial_mask_prob=wifi_spatial_mask_prob,
        norm_mode=norm_mode,
        generator=gen,
        return_metadata=False,
    )
    return wifi_c, video_c


# ===========================================================================
# TEST-ONLY DEGRADATION SUITE (MUST NOT BE CALLED BY apply_train_corruption)
# ===========================================================================


def apply_cutout_fixed(
    video: torch.Tensor,
    *,
    area_frac: float = 0.50,
    camera_slots: Optional[Sequence[int]] = None,
    fill_mode: str = "zero",
    mode: str = "center",
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = 12345,
) -> torch.Tensor:
    """TEST-ONLY: deterministic cutout occlusion at a fixed area fraction."""
    if area_frac <= 0.0:
        return video.clone()
    rgb = to_rgb01(video, norm_mode=norm_mode, clamp=True)
    batch_size, total_ch, height, width = rgb.shape
    num_cams = total_ch // 3
    slots = _resolve_camera_slots(num_cams, camera_slots)
    gen = _make_generator(rgb.device, generator=generator, seed=seed) if mode == "random" else None

    for b in range(batch_size):
        for slot in slots:
            c0, c1 = slot * 3, slot * 3 + 3
            frame = rgb[b, c0:c1]
            if mode == "center":
                rect_h, rect_w = _compute_rect_hw(height, width, area_frac, gen=None)
                top = (height - rect_h) // 2
                left = (width - rect_w) // 2
                fill_val = float(frame.mean().item()) if fill_mode == "mean_gray" else 0.0
                frame = frame.clone()
                frame[:, top : top + rect_h, left : left + rect_w] = fill_val
                rgb[b, c0:c1] = torch.clamp(frame, 0.0, 1.0)
            elif mode == "random":
                assert gen is not None
                rgb[b, c0:c1] = _apply_cutout_frame(
                    frame,
                    gen,
                    area_min=area_frac,
                    area_max=area_frac,
                    fill_mode=fill_mode,
                )
            else:
                raise ValueError(f"Unsupported cutout mode={mode!r}; expected 'center' or 'random'")

    return from_rgb01(rgb, norm_mode=norm_mode, clamp_input=True)


def _derive_camera_seed(base_seed: int, op_name: str, cam_id: int) -> int:
    """Stable SHA256-derived per-camera seed so V3 gets identical noise across scopes."""
    digest = hashlib.sha256(f"{int(base_seed)}::{op_name}::cam_{int(cam_id)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def apply_unseen_lowlight(
    video: torch.Tensor,
    *,
    gamma: float = 4.0,
    noise_std: Optional[float] = None,
    shot_scale: Optional[float] = None,
    camera_slots: Optional[Sequence[int]] = None,
    camera_ids: Optional[Sequence[int]] = None,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    generator: Optional[torch.Generator] = None,
    seed: Optional[int] = 12345,
) -> torch.Tensor:
    """TEST-ONLY UNSEEN: gamma darkening + Poisson/Gaussian dark shot noise in ``[0, 1]`` RGB."""
    if gamma <= 1.0 and not noise_std and not shot_scale:
        return video.clone()
    rgb = to_rgb01(video, norm_mode=norm_mode, clamp=True)
    _, total_ch, _, _ = rgb.shape
    num_cams = total_ch // 3
    slots = _resolve_camera_slots(num_cams, camera_slots)
    if camera_ids is not None and len(camera_ids) != len(slots):
        raise ValueError(
            f"camera_ids length ({len(camera_ids)}) must match camera_slots length ({len(slots)})"
        )
    shared_gen = None if (camera_ids is not None and generator is None and seed is not None) else _make_generator(
        rgb.device, generator=generator, seed=seed
    )

    severity = max(0.0, float(gamma) - 1.0)
    eff_read_std = float(noise_std) if noise_std is not None else 0.005 * severity
    eff_shot_scale = float(shot_scale) if shot_scale is not None else 0.0005 * severity

    for idx_in_list, slot in enumerate(slots):
        c0, c1 = slot * 3, slot * 3 + 3
        dark = torch.clamp(rgb[:, c0:c1], 0.0, 1.0).pow(float(gamma))
        if eff_read_std > 0.0 or eff_shot_scale > 0.0:
            if shared_gen is not None:
                cam_gen = shared_gen
            else:
                assert camera_ids is not None and seed is not None
                cam_seed = _derive_camera_seed(int(seed), f"lowlight_g{float(gamma)}", int(camera_ids[idx_in_list]))
                cam_gen = _make_generator(rgb.device, seed=cam_seed)
            # Heteroscedastic Poisson-Gaussian dark noise approximation (pure PyTorch)
            var = torch.clamp(dark * eff_shot_scale + eff_read_std ** 2, min=0.0)
            noise = _randn_on(dark.shape, cam_gen, dark.device, dark.dtype) * torch.sqrt(var)
            dark = dark + noise
        rgb[:, c0:c1] = torch.clamp(dark, 0.0, 1.0)

    return from_rgb01(rgb, norm_mode=norm_mode, clamp_input=True)


def build_motion_blur_kernel(
    kernel_size: int,
    direction: str = "horizontal",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized pure-PyTorch ``(1, 1, k, k)`` directional motion blur kernel."""
    k = int(kernel_size)
    if k <= 1:
        return torch.ones((1, 1, 1, 1), device=device, dtype=dtype)
    if k % 2 == 0:
        k += 1
    kernel = torch.zeros((k, k), device=device, dtype=dtype)
    if direction == "horizontal":
        kernel[k // 2, :] = 1.0
    elif direction == "vertical":
        kernel[:, k // 2] = 1.0
    elif direction == "diagonal":
        idx = torch.arange(k, device=device)
        kernel[idx, idx] = 1.0
    else:
        raise ValueError(
            f"Unsupported motion blur direction={direction!r}; "
            "expected 'horizontal', 'vertical', or 'diagonal'"
        )
    kernel = kernel / torch.clamp(kernel.sum(), min=1e-12)
    return kernel.view(1, 1, k, k)


def apply_unseen_motion_blur(
    video: torch.Tensor,
    *,
    kernel_size: int = 11,
    direction: str = "horizontal",
    camera_slots: Optional[Sequence[int]] = None,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
) -> torch.Tensor:
    """TEST-ONLY UNSEEN: directional motion blur implemented with pure PyTorch ``F.conv2d``."""
    k = int(kernel_size)
    if k <= 1:
        return video.clone()
    if k % 2 == 0:
        k += 1
    rgb = to_rgb01(video, norm_mode=norm_mode, clamp=True)
    _, total_ch, height, width = rgb.shape
    num_cams = total_ch // 3
    slots = _resolve_camera_slots(num_cams, camera_slots)

    base_kernel = build_motion_blur_kernel(
        k, direction=direction, device=rgb.device, dtype=rgb.dtype
    )
    weight = base_kernel.repeat(3, 1, 1, 1)  # (3, 1, k, k) depthwise
    pad = k // 2
    # Reflect padding requires pad < spatial dimension; fall back to replicate if frame is very small.
    pad_mode = "reflect" if (pad < height and pad < width) else "replicate"

    for slot in slots:
        c0, c1 = slot * 3, slot * 3 + 3
        padded = F.pad(rgb[:, c0:c1], (pad, pad, pad, pad), mode=pad_mode)
        blurred = F.conv2d(padded, weight, groups=3)
        rgb[:, c0:c1] = torch.clamp(blurred, 0.0, 1.0)

    return from_rgb01(rgb, norm_mode=norm_mode, clamp_input=True)


def resolve_freeze_source_indices(
    num_samples: int,
    *,
    lag: int = 30,
    frame_indices: Optional[Sequence[int]] = None,
    full_video_len: Optional[int] = None,
    allowed_history_indices: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, bool, str]:
    """Resolve safe ``t - lag`` source indices for frozen-frame blackout.

    Returns ``(source_indices, use_full_video, boundary_rule)``:
        - If ``full_video_len`` and ``frame_indices`` are supplied AND every ``t - lag``
          is in ``[0, full_video_len)`` and strictly within ``allowed_history_indices``
          (when given), returns physical ``t - lag`` indices into ``full_video`` with
          ``boundary_rule = "exact_physical_t_minus_30_guard_allowed"``.
        - Otherwise segments ``frame_indices`` (or implicit ``0..num_samples-1``) into
          maximal contiguous runs (``t[i] == t[i-1] + 1``) and clamps ``t - lag`` to the
          start of each frame's own contiguous segment so indices NEVER cross a gap,
          with ``boundary_rule = "contiguous_segment_clamp"``.
    """
    eff_lag = max(0, int(lag))
    if frame_indices is None:
        src = torch.clamp(torch.arange(num_samples, dtype=torch.long) - eff_lag, min=0)
        return src, False, "contiguous_segment_clamp"

    idx_list = [int(t) for t in frame_indices]
    if len(idx_list) != num_samples:
        raise ValueError(
            f"frame_indices length ({len(idx_list)}) does not match video length ({num_samples})."
        )

    if full_video_len is not None and num_samples > 0:
        allowed_set = (
            {int(x) for x in allowed_history_indices}
            if allowed_history_indices is not None
            else None
        )
        physical_src = [t - eff_lag for t in idx_list]
        all_valid = all(
            0 <= st < int(full_video_len) and (allowed_set is None or st in allowed_set)
            for st in physical_src
        )
        if all_valid:
            return (
                torch.tensor(physical_src, dtype=torch.long),
                True,
                "exact_physical_t_minus_30_guard_allowed",
            )

    # Contiguous segment clamp: never cross temporal gaps.
    row_src: List[int] = [0] * num_samples
    if num_samples > 0:
        seg_start = 0
        for i in range(num_samples):
            if i > 0 and idx_list[i] != idx_list[i - 1] + 1:
                seg_start = i
            row_src[i] = max(seg_start, i - eff_lag)
    return torch.tensor(row_src, dtype=torch.long), False, "contiguous_segment_clamp"


def apply_unseen_blackout(
    video: torch.Tensor,
    *,
    mode: str = "black",
    lag: int = 30,
    camera_slots: Optional[Sequence[int]] = None,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    frame_indices: Optional[Sequence[int]] = None,
    full_video: Optional[torch.Tensor] = None,
    allowed_history_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """TEST-ONLY UNSEEN: full camera signal loss (``black`` all-zero or ``freeze_lag30``)."""
    rgb = to_rgb01(video, norm_mode=norm_mode, clamp=True)
    batch_size, total_ch, _, _ = rgb.shape
    num_cams = total_ch // 3
    slots = _resolve_camera_slots(num_cams, camera_slots)

    if mode == "black":
        for slot in slots:
            c0, c1 = slot * 3, slot * 3 + 3
            rgb[:, c0:c1] = 0.0
    elif mode in ("freeze_lag30", "freeze"):
        src_idx, use_full, _ = resolve_freeze_source_indices(
            batch_size,
            lag=lag,
            frame_indices=frame_indices,
            full_video_len=int(full_video.shape[0]) if full_video is not None else None,
            allowed_history_indices=allowed_history_indices,
        )
        src_idx = src_idx.to(device=rgb.device)
        if use_full and full_video is not None:
            src_rgb_full = to_rgb01(full_video, norm_mode=norm_mode, clamp=True)
            frozen_src = src_rgb_full.index_select(0, src_idx)
        else:
            frozen_src = rgb.index_select(0, src_idx)
        for slot in slots:
            c0, c1 = slot * 3, slot * 3 + 3
            rgb[:, c0:c1] = frozen_src[:, c0:c1]
    else:
        raise ValueError(f"Unsupported blackout mode={mode!r}; expected 'black' or 'freeze_lag30'")

    return from_rgb01(rgb, norm_mode=norm_mode, clamp_input=True)


def apply_test_visual_regime(
    video: torch.Tensor,
    regime: str,
    *,
    camera_slots: Optional[Sequence[int]] = None,
    camera_ids: Optional[Sequence[int]] = None,
    norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
    seed: int = 12345,
    frame_indices: Optional[Sequence[int]] = None,
    full_video: Optional[torch.Tensor] = None,
    allowed_history_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """TEST-ONLY dispatcher for canonical visual degradation regimes."""
    if regime == "clean":
        return video.clone()
    if regime == "seen_cutout_50":
        return apply_cutout_fixed(
            video,
            area_frac=0.50,
            camera_slots=camera_slots,
            fill_mode="zero",
            mode="center",
            norm_mode=norm_mode,
            seed=seed,
        )
    if regime == "unseen_lowlight_g4":
        return apply_unseen_lowlight(
            video,
            gamma=4.0,
            camera_slots=camera_slots,
            camera_ids=camera_ids,
            norm_mode=norm_mode,
            seed=seed,
        )
    if regime == "unseen_motion_blur_k17":
        return apply_unseen_motion_blur(
            video,
            kernel_size=17,
            direction="horizontal",
            camera_slots=camera_slots,
            norm_mode=norm_mode,
        )
    if regime == "unseen_blackout":
        return apply_unseen_blackout(
            video,
            mode="black",
            camera_slots=camera_slots,
            norm_mode=norm_mode,
        )
    if regime == "unseen_freeze_lag30":
        return apply_unseen_blackout(
            video,
            mode="freeze_lag30",
            lag=30,
            camera_slots=camera_slots,
            norm_mode=norm_mode,
            frame_indices=frame_indices,
            full_video=full_video,
            allowed_history_indices=allowed_history_indices,
        )
    if regime.startswith("seen_cutout_"):
        pct = float(regime.split("_")[-1]) / 100.0
        return apply_cutout_fixed(
            video,
            area_frac=pct,
            camera_slots=camera_slots,
            fill_mode="zero",
            mode="center",
            norm_mode=norm_mode,
            seed=seed,
        )
    if regime.startswith("unseen_lowlight_g"):
        gamma = float(regime.split("_g")[-1])
        return apply_unseen_lowlight(
            video,
            gamma=gamma,
            camera_slots=camera_slots,
            camera_ids=camera_ids,
            norm_mode=norm_mode,
            seed=seed,
        )
    if regime.startswith("unseen_motion_blur_k"):
        k = int(regime.split("_k")[-1])
        return apply_unseen_motion_blur(
            video,
            kernel_size=k,
            direction="horizontal",
            camera_slots=camera_slots,
            norm_mode=norm_mode,
        )
    raise ValueError(f"Unknown test visual regime: {regime!r}")


__all__ = [
    "CUTOUT_SWEEP_FRACS",
    "DEFAULT_VIDEO_NORM_MODE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LOWLIGHT_SWEEP_GAMMAS",
    "MOTION_BLUR_SWEEP_KERNELS",
    "SEEN_TRAIN_CORRUPTION_NAMES",
    "SEEN_TRAIN_VISUAL_OPS",
    "UNSEEN_TEST_CORRUPTION_NAMES",
    "VALID_NORM_MODES",
    "apply_cutout_fixed",
    "apply_seen_wifi_corruption",
    "apply_test_visual_regime",
    "apply_train_corruption",
    "apply_unseen_blackout",
    "apply_unseen_lowlight",
    "apply_unseen_motion_blur",
    "apply_val_seen_corruption",
    "build_motion_blur_kernel",
    "from_rgb01",
    "resolve_freeze_source_indices",
    "to_rgb01",
]
