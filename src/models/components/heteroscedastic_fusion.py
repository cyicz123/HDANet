"""Lightweight uncertainty-aware heteroscedastic precision fusion models (Route 1).

Both ``HeteroBayesFusionNet`` and ``DetGateFusionNet`` share:
- Identical frozen pretrained backbones (``DetectionLeNet`` + per-camera ``DetectionResNet34``),
  locked in ``.eval()`` via overridden ``train()`` with ``requires_grad=False``;
- Pure-PyTorch sensor quality cue extractors (no ``cv2`` / ``sklearn``);
- Train-clean z-score normalization buffers persisted inside checkpoints;
- Exactly matched lightweight trainable parameter counts (< 0.5M each).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.data.sensor_corruptions import DEFAULT_VIDEO_NORM_MODE, to_rgb01
from src.models.components.pretrained_utils import (
    freeze_module,
    load_video_backbones,
    load_wifi_backbone,
)
from src.utils import RankedLogger

VISUAL_CUE_DIM = 5
WIFI_CUE_DIM = 3

_LAPLACIAN_3X3 = torch.tensor(
    [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]],
    dtype=torch.float32,
)
_SOBEL_X_3X3 = torch.tensor(
    [[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]],
    dtype=torch.float32,
)
_SOBEL_Y_3X3 = torch.tensor(
    [[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]],
    dtype=torch.float32,
)


def compute_visual_quality_cues(x_rgb01: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute 5 pure-PyTorch visual quality cues from physical ``[0, 1]`` RGB frames.

    Args:
        x_rgb01: Tensor shaped ``(B, 3, H, W)`` in physical ``[0, 1]`` RGB.
        eps: Numerical stabilizer for Sobel gradient norm.

    Returns:
        Tensor shaped ``(B, 5)`` with columns:
        ``[luma_mean, luma_std, laplacian_energy, sobel_grad_mean, dark_pixel_frac]``.
    """
    if x_rgb01.ndim != 4 or x_rgb01.shape[1] != 3:
        raise ValueError(f"Expected (B, 3, H, W) RGB tensor, got {tuple(x_rgb01.shape)}")

    rgb = torch.clamp(x_rgb01, 0.0, 1.0)
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

    luma_mean = gray.mean(dim=(1, 2, 3))
    luma_std = gray.std(dim=(1, 2, 3), unbiased=False)

    lap_k = _LAPLACIAN_3X3.to(device=gray.device, dtype=gray.dtype)
    sx_k = _SOBEL_X_3X3.to(device=gray.device, dtype=gray.dtype)
    sy_k = _SOBEL_Y_3X3.to(device=gray.device, dtype=gray.dtype)

    lap = F.conv2d(gray, lap_k, padding=1)
    laplacian_energy = torch.log1p(lap.abs().mean(dim=(1, 2, 3)))

    gx = F.conv2d(gray, sx_k, padding=1)
    gy = F.conv2d(gray, sy_k, padding=1)
    sobel_grad_mean = torch.sqrt(gx * gx + gy * gy + eps).mean(dim=(1, 2, 3))

    dark_pixel_frac = (gray < 0.05).to(gray.dtype).mean(dim=(1, 2, 3))

    return torch.stack(
        [luma_mean, luma_std, laplacian_energy, sobel_grad_mean, dark_pixel_frac],
        dim=1,
    )


def compute_wifi_quality_cues(w_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute 3 pure-PyTorch wireless quality cues from WiFi density maps.

    Args:
        w_map: Tensor shaped ``(B, 1, H, W)``.
        eps: Numerical stabilizer for entropy and peak-to-mean ratio.

    Returns:
        Tensor shaped ``(B, 3)`` with columns:
        ``[log_mass, spatial_entropy, peak_to_mean]``.
    """
    if w_map.ndim != 4:
        raise ValueError(f"Expected (B, C, H, W) WiFi map tensor, got {tuple(w_map.shape)}")

    pos = F.relu(w_map).flatten(1)
    mass = pos.sum(dim=1)
    log_mass = torch.log1p(mass)

    has_mass = mass > eps
    safe_mass = torch.clamp(mass, min=eps).unsqueeze(1)
    probs = pos / safe_mass
    raw_entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=1)
    max_entropy = math.log(max(int(pos.shape[1]), 2))
    norm_entropy = raw_entropy / max_entropy
    spatial_entropy = torch.where(has_mass, norm_entropy, torch.zeros_like(norm_entropy))

    peak = pos.max(dim=1).values
    mean_val = pos.mean(dim=1)
    peak_to_mean = torch.log1p(peak / (mean_val + eps))

    return torch.stack([log_mass, spatial_entropy, peak_to_mean], dim=1)


def bayesian_inverse_variance_fusion(
    mu_v: torch.Tensor,
    log_var_v: torch.Tensor,
    mu_w_cal: torch.Tensor,
    log_var_w: torch.Tensor,
    visible_zone_indices: List[int],
    output_size: int = 5,
    log_var_min: float = -4.0,
    log_var_max: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable closed-form Bayesian inverse-variance fusion.

    Returns ``(preds, log_var_fused, vis_weights)`` with shapes ``(B, 5)``, ``(B, 5)``, ``(B, K)``.
    """
    s_v_all = torch.clamp(log_var_v, min=log_var_min, max=log_var_max)
    s_w_all = torch.clamp(log_var_w, min=log_var_min, max=log_var_max)

    zone_to_slot = {z: k for k, z in enumerate(visible_zone_indices)}
    pred_cols: List[torch.Tensor] = []
    lv_cols: List[torch.Tensor] = []
    w_vis_slots: List[Optional[torch.Tensor]] = [None] * len(visible_zone_indices)

    for z in range(output_size):
        if z in zone_to_slot:
            k = zone_to_slot[z]
            s_v = s_v_all[:, k]
            s_w = s_w_all[:, z]
            w_vis = torch.sigmoid(s_w - s_v)
            log_var_f = -torch.logaddexp(-s_v, -s_w)
            y_z = w_vis * mu_v[:, k] + (1.0 - w_vis) * mu_w_cal[:, z]
            w_vis_slots[k] = w_vis
            pred_cols.append(y_z)
            lv_cols.append(log_var_f)
        else:
            pred_cols.append(mu_w_cal[:, z])
            lv_cols.append(s_w_all[:, z])

    preds = torch.stack(pred_cols, dim=1)
    log_var_fused = torch.stack(lv_cols, dim=1)
    if w_vis_slots:
        vis_weights = torch.stack([w for w in w_vis_slots if w is not None], dim=1)
    else:
        vis_weights = mu_w_cal.new_empty((mu_w_cal.shape[0], 0))
    return preds, log_var_fused, vis_weights


def _init_near_zero_linear(layer: nn.Linear, std: float = 1e-3) -> None:
    """Initialize output head layer near zero so predictions start at unimodal anchors."""
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class _BaseQualityFusionNet(nn.Module):
    """Shared frozen backbones, quality cues, z-score buffers, and lightweight MLP heads."""

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
        *,
        use_quality_cues: bool = True,
        hidden_dim: int = 64,
        wifi_proj_dim: int = 128,
        video_norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
        cue_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.log = RankedLogger(self.__class__.__name__)

        self.fusion_video_scheme = int(fusion_config.get("fusion_video_scheme", 3))
        self.video_list = [int(c) for c in fusion_config.get("video_indices", [3, 5, 4, 2, 1])]
        self.output_size = int(fusion_config.get("output_size", 5))
        self.use_quality_cues = bool(use_quality_cues)
        self.hidden_dim = int(hidden_dim)
        self.wifi_proj_dim = int(wifi_proj_dim)
        self.video_norm_mode = str(video_norm_mode)
        self.cue_eps = float(cue_eps)

        self.visible_cameras = [int(c) for c in self.video_list[: self.fusion_video_scheme]]
        self.visible_zone_indices = [
            c - 1 for c in self.visible_cameras if 1 <= c <= self.output_size
        ]
        if len(self.visible_zone_indices) != self.fusion_video_scheme:
            raise ValueError(
                f"Expected {self.fusion_video_scheme} visible zone indices in 1..{self.output_size}, "
                f"got cameras {self.visible_cameras}"
            )
        if len(set(self.visible_zone_indices)) != len(self.visible_zone_indices):
            raise ValueError(f"Duplicate cameras in visible_cameras={self.visible_cameras}")
        self.blind_zone_indices = [
            z for z in range(self.output_size) if z not in self.visible_zone_indices
        ]

        # Enforce frozen eval-locked pretrained backbones with Protocol B safety metadata
        wifi_cfg = dict(wifi_config)
        wifi_cfg["freeze"] = True
        video_cfg = dict(video_config)
        video_cfg["freeze"] = True

        self._wifi_expected_split_protocol = wifi_cfg.get("expected_split_protocol")
        self._wifi_pretrained_path = wifi_cfg.get("pretrained_path")
        self._video_expected_split_protocol = video_cfg.get("expected_split_protocol")
        self._video_pretrained_list = list(video_cfg.get("pretrained_list") or [])

        self.lenet, self._freeze_wifi = load_wifi_backbone(wifi_cfg, log=self.log)
        self.resnet_models, self._freeze_video = load_video_backbones(
            video_config=video_cfg,
            fusion_video_scheme=self.fusion_video_scheme,
            video_list=self.video_list,
            log=self.log,
        )
        freeze_module(self.lenet)
        for resnet in self.resnet_models:
            freeze_module(resnet)
        self._freeze_wifi = True
        self._freeze_video = True

        # Train-clean z-score buffers (persisted in state_dict / checkpoints)
        self.register_buffer("vis_cue_mean", torch.zeros(VISUAL_CUE_DIM, dtype=torch.float32))
        self.register_buffer("vis_cue_std", torch.ones(VISUAL_CUE_DIM, dtype=torch.float32))
        self.register_buffer("wifi_cue_mean", torch.zeros(WIFI_CUE_DIM, dtype=torch.float32))
        self.register_buffer("wifi_cue_std", torch.ones(WIFI_CUE_DIM, dtype=torch.float32))
        self.register_buffer("cue_stats_fitted", torch.tensor(False, dtype=torch.bool))

        # Visual residual heads: 512 (ResNet pooled) + 1 (y_vis_raw) + optional 5 (vis cues)
        vis_in_dim = 512 + 1 + (VISUAL_CUE_DIM if self.use_quality_cues else 0)
        self.vis_heads = nn.ModuleList()
        for _ in range(self.fusion_video_scheme):
            out_linear = nn.Linear(self.hidden_dim, 2)
            _init_near_zero_linear(out_linear)
            self.vis_heads.append(
                nn.Sequential(
                    nn.Linear(vis_in_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.GELU(),
                    out_linear,
                )
            )

        # WiFi projection: 128 (AdaptiveAvgPool2d 4x2 of [16,35,20]) + 84 (frozen fc2 penultimate)
        self.wifi_proj = nn.Sequential(
            nn.Linear(128 + 84, self.wifi_proj_dim),
            nn.LayerNorm(self.wifi_proj_dim),
            nn.GELU(),
        )
        wifi_in_dim = (
            self.wifi_proj_dim
            + self.output_size
            + (WIFI_CUE_DIM if self.use_quality_cues else 0)
        )
        wifi_out_linear = nn.Linear(self.hidden_dim, self.output_size * 2)
        _init_near_zero_linear(wifi_out_linear)
        self.wifi_head = nn.Sequential(
            nn.Linear(wifi_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            wifi_out_linear,
        )

    def train(self, mode: bool = True) -> "_BaseQualityFusionNet":
        """Keep frozen WiFi/Video backbones strictly locked in eval mode."""
        super().train(mode)
        if getattr(self, "lenet", None) is not None:
            self.lenet.eval()
        if getattr(self, "resnet_models", None) is not None:
            for resnet in self.resnet_models:
                resnet.eval()
        return self

    def _normalize_vis_cues(self, cues: torch.Tensor) -> torch.Tensor:
        mean = self.vis_cue_mean.to(device=cues.device, dtype=cues.dtype)
        std = torch.clamp(
            self.vis_cue_std.to(device=cues.device, dtype=cues.dtype),
            min=self.cue_eps,
        )
        return (cues - mean) / std

    def _normalize_wifi_cues(self, cues: torch.Tensor) -> torch.Tensor:
        mean = self.wifi_cue_mean.to(device=cues.device, dtype=cues.dtype)
        std = torch.clamp(
            self.wifi_cue_std.to(device=cues.device, dtype=cues.dtype),
            min=self.cue_eps,
        )
        return (cues - mean) / std

    @torch.no_grad()
    def fit_cue_stats(
        self,
        dataloader: Any,
        device: Optional[torch.device] = None,
        max_batches: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """Fit train-clean z-score statistics for sensor quality cues and store in buffers."""
        target_device = device if device is not None else self.vis_cue_mean.device
        vis_chunks: List[torch.Tensor] = []
        wifi_chunks: List[torch.Tensor] = []

        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            (wifi, video), _ = batch
            wifi = wifi.to(target_device)
            wifi_chunks.append(compute_wifi_quality_cues(wifi).detach().cpu())

            if self.fusion_video_scheme > 0 and video is not None and video.numel() > 0:
                video = video.to(target_device)
                rgb = to_rgb01(video, norm_mode=self.video_norm_mode, clamp=True)
                for k in range(self.fusion_video_scheme):
                    frame = rgb[:, k * 3 : k * 3 + 3]
                    vis_chunks.append(compute_visual_quality_cues(frame).detach().cpu())

        if not wifi_chunks:
            raise ValueError("Cannot fit cue stats on an empty dataloader.")

        wifi_all = torch.cat(wifi_chunks, dim=0).to(torch.float32)
        w_mean = wifi_all.mean(dim=0)
        w_std = torch.clamp(wifi_all.std(dim=0, unbiased=False), min=self.cue_eps)
        self.wifi_cue_mean.copy_(w_mean.to(self.wifi_cue_mean.device))
        self.wifi_cue_std.copy_(w_std.to(self.wifi_cue_std.device))

        if vis_chunks:
            vis_all = torch.cat(vis_chunks, dim=0).to(torch.float32)
            v_mean = vis_all.mean(dim=0)
            v_std = torch.clamp(vis_all.std(dim=0, unbiased=False), min=self.cue_eps)
            self.vis_cue_mean.copy_(v_mean.to(self.vis_cue_mean.device))
            self.vis_cue_std.copy_(v_std.to(self.vis_cue_std.device))

        self.cue_stats_fitted.fill_(True)
        return {
            "vis_cue_mean": self.vis_cue_mean.detach().cpu().tolist(),
            "vis_cue_std": self.vis_cue_std.detach().cpu().tolist(),
            "wifi_cue_mean": self.wifi_cue_mean.detach().cpu().tolist(),
            "wifi_cue_std": self.wifi_cue_std.detach().cpu().tolist(),
        }

    @torch.no_grad()
    def _extract_frozen_wifi(
        self, wifi_data: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract detached pooled+penultimate features (B, 212) and raw counts (B, 5)."""
        self.lenet.eval()
        tokens = self.lenet.extract_features(wifi_data)  # (B, 16, 700)
        batch_size, channels, num_tok = tokens.shape
        if num_tok == 35 * 20:
            spatial = tokens.view(batch_size, channels, 35, 20)
            pooled_map = F.adaptive_avg_pool2d(spatial, (4, 2)).flatten(1)  # (B, 128)
        else:
            pooled_map = F.adaptive_avg_pool1d(tokens, 8).flatten(1)  # (B, 128)
        flat = tokens.flatten(1)
        h1 = F.relu(self.lenet.fc1(flat))
        h2 = F.relu(self.lenet.fc2(h1))  # (B, 84)
        y_wifi_raw = self.lenet.fc3(h2)  # (B, 5)
        feat = torch.cat([pooled_map, h2], dim=1)
        return feat.detach(), y_wifi_raw.detach()

    @torch.no_grad()
    def _extract_frozen_camera(
        self, camera_slot: int, video_data: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract detached ResNet pooled feat (B, 512), raw count (B, 1), and RGB [0,1] frame."""
        c0 = camera_slot * 3
        c1 = c0 + 3
        frame = video_data[:, c0:c1, :, :]
        resnet = self.resnet_models[camera_slot]
        resnet.eval()
        tokens = resnet.extract_features(frame)  # (B, 15, 512)
        pooled = resnet.avgpool(tokens.transpose(1, 2)).flatten(1)  # (B, 512)
        y_vis_raw = resnet.fc(pooled)  # (B, 1)
        frame_rgb01 = to_rgb01(frame, norm_mode=self.video_norm_mode, clamp=True)
        return pooled.detach(), y_vis_raw.detach(), frame_rgb01.detach()

    @torch.no_grad()
    def extract_unimodal_predictions(
        self, x: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return raw frozen unimodal predictions ``(y_vis_raw (B, K), y_wifi_raw (B, 5))``."""
        wifi_data, video_data = x
        _, y_wifi_raw = self._extract_frozen_wifi(wifi_data)
        vis_preds: List[torch.Tensor] = []
        for k in range(self.fusion_video_scheme):
            _, y_vis_raw, _ = self._extract_frozen_camera(k, video_data)
            vis_preds.append(y_vis_raw.squeeze(1))
        if vis_preds:
            y_vis_all = torch.stack(vis_preds, dim=1)
        else:
            y_vis_all = y_wifi_raw.new_empty((y_wifi_raw.shape[0], 0))
        return y_vis_all, y_wifi_raw

    def _encode_heads(
        self, x: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(mu_v, aux_v, mu_w, aux_w)`` across all cameras and WiFi zones."""
        wifi_data, video_data = x
        wifi_feat, y_wifi_raw = self._extract_frozen_wifi(wifi_data)
        wifi_proj = self.wifi_proj(wifi_feat)

        wifi_parts = [wifi_proj, y_wifi_raw]
        if self.use_quality_cues:
            w_cues = self._normalize_wifi_cues(compute_wifi_quality_cues(wifi_data))
            wifi_parts.append(w_cues)
        wifi_out = self.wifi_head(torch.cat(wifi_parts, dim=1))
        delta_w = wifi_out[:, : self.output_size]
        aux_w = wifi_out[:, self.output_size :]
        mu_w = F.relu(y_wifi_raw + delta_w)

        mu_v_list: List[torch.Tensor] = []
        aux_v_list: List[torch.Tensor] = []
        for k in range(self.fusion_video_scheme):
            pooled, y_vis_raw, frame_rgb01 = self._extract_frozen_camera(k, video_data)
            vis_parts = [pooled, y_vis_raw]
            if self.use_quality_cues:
                v_cues = self._normalize_vis_cues(compute_visual_quality_cues(frame_rgb01))
                vis_parts.append(v_cues)
            vis_out = self.vis_heads[k](torch.cat(vis_parts, dim=1))
            delta_v = vis_out[:, 0:1]
            aux_v = vis_out[:, 1]
            mu_v_k = F.relu(y_vis_raw + delta_v).squeeze(1)
            mu_v_list.append(mu_v_k)
            aux_v_list.append(aux_v)

        if mu_v_list:
            mu_v = torch.stack(mu_v_list, dim=1)
            aux_v_all = torch.stack(aux_v_list, dim=1)
        else:
            mu_v = mu_w.new_empty((mu_w.shape[0], 0))
            aux_v_all = mu_w.new_empty((mu_w.shape[0], 0))

        return mu_v, aux_v_all, mu_w, aux_w


class HeteroBayesFusionNet(_BaseQualityFusionNet):
    """Primary Route 1 model: heteroscedastic Beta-NLL heads + closed-form Bayesian fusion."""

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
        *,
        use_quality_cues: bool = True,
        use_alpha_calib: bool = True,
        lambda_alpha: float = 10.0,
        alpha_min: float = 0.3,
        alpha_max: float = 3.0,
        log_var_min: float = -4.0,
        log_var_max: float = 6.0,
        hidden_dim: int = 64,
        wifi_proj_dim: int = 128,
        video_norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
        cue_eps: float = 1e-5,
    ) -> None:
        super().__init__(
            wifi_config=wifi_config,
            video_config=video_config,
            fusion_config=fusion_config,
            use_quality_cues=use_quality_cues,
            hidden_dim=hidden_dim,
            wifi_proj_dim=wifi_proj_dim,
            video_norm_mode=video_norm_mode,
            cue_eps=cue_eps,
        )
        self.use_alpha_calib = bool(use_alpha_calib)
        self.lambda_alpha = float(lambda_alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

    def _compute_alpha_t(
        self,
        mu_v: torch.Tensor,
        log_var_v: torch.Tensor,
        mu_w: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = mu_w.shape[0]
        if not self.use_alpha_calib or self.fusion_video_scheme == 0:
            return torch.ones((batch_size, 1), device=mu_w.device, dtype=mu_w.dtype)
        tau_v = torch.exp(-log_var_v)  # (B, K)
        mu_w_vis = mu_w[:, self.visible_zone_indices]  # (B, K)
        num = (tau_v * mu_v * mu_w_vis).sum(dim=1, keepdim=True) + self.lambda_alpha
        den = (tau_v * (mu_w_vis * mu_w_vis)).sum(dim=1, keepdim=True) + self.lambda_alpha
        return torch.clamp(num / torch.clamp(den, min=1e-6), min=self.alpha_min, max=self.alpha_max)

    def forward_dict(self, x: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mu_v, raw_s_v, mu_w, raw_s_w = self._encode_heads(x)
        log_var_v = torch.clamp(raw_s_v, min=self.log_var_min, max=self.log_var_max)
        log_var_w = torch.clamp(raw_s_w, min=self.log_var_min, max=self.log_var_max)

        alpha_t = self._compute_alpha_t(mu_v, log_var_v, mu_w)
        mu_w_cal = alpha_t * mu_w

        preds, log_var_fused, vis_weights = bayesian_inverse_variance_fusion(
            mu_v=mu_v,
            log_var_v=log_var_v,
            mu_w_cal=mu_w_cal,
            log_var_w=log_var_w,
            visible_zone_indices=self.visible_zone_indices,
            output_size=self.output_size,
            log_var_min=self.log_var_min,
            log_var_max=self.log_var_max,
        )
        return {
            "preds": preds,
            "mu_v": mu_v,
            "log_var_v": log_var_v,
            "mu_w": mu_w,
            "mu_w_cal": mu_w_cal,
            "log_var_w": log_var_w,
            "log_var_fused": log_var_fused,
            "vis_weights": vis_weights,
            "alpha_t": alpha_t,
        }

    def forward(
        self,
        x: Tuple[torch.Tensor, torch.Tensor],
        return_dict: bool = False,
    ) -> Any:
        out = self.forward_dict(x)
        return out if return_dict else out["preds"]


class DetGateFusionNet(_BaseQualityFusionNet):
    """Exact-param-matched deterministic sigmoid-gate control (trained strictly with L1 loss)."""

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
        *,
        use_quality_cues: bool = True,
        hidden_dim: int = 64,
        wifi_proj_dim: int = 128,
        video_norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
        cue_eps: float = 1e-5,
    ) -> None:
        super().__init__(
            wifi_config=wifi_config,
            video_config=video_config,
            fusion_config=fusion_config,
            use_quality_cues=use_quality_cues,
            hidden_dim=hidden_dim,
            wifi_proj_dim=wifi_proj_dim,
            video_norm_mode=video_norm_mode,
            cue_eps=cue_eps,
        )

    def forward_dict(self, x: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mu_v, gate_logit_v, mu_w, gate_logit_w = self._encode_heads(x)
        zone_to_slot = {z: k for k, z in enumerate(self.visible_zone_indices)}

        pred_cols: List[torch.Tensor] = []
        vis_w_slots: List[Optional[torch.Tensor]] = [None] * len(self.visible_zone_indices)
        for z in range(self.output_size):
            if z in zone_to_slot:
                k = zone_to_slot[z]
                g_z = torch.sigmoid(gate_logit_v[:, k] - gate_logit_w[:, z])
                y_z = g_z * mu_v[:, k] + (1.0 - g_z) * mu_w[:, z]
                vis_w_slots[k] = g_z
                pred_cols.append(y_z)
            else:
                pred_cols.append(mu_w[:, z])

        preds = torch.stack(pred_cols, dim=1)
        if vis_w_slots:
            vis_weights = torch.stack([w for w in vis_w_slots if w is not None], dim=1)
        else:
            vis_weights = mu_w.new_empty((mu_w.shape[0], 0))

        return {
            "preds": preds,
            "mu_v": mu_v,
            "mu_w": mu_w,
            "mu_w_cal": mu_w,
            "vis_weights": vis_weights,
            "alpha_t": torch.ones((mu_w.shape[0], 1), device=mu_w.device, dtype=mu_w.dtype),
        }

    def forward(
        self,
        x: Tuple[torch.Tensor, torch.Tensor],
        return_dict: bool = False,
    ) -> Any:
        out = self.forward_dict(x)
        return out if return_dict else out["preds"]


__all__ = [
    "DetGateFusionNet",
    "HeteroBayesFusionNet",
    "VISUAL_CUE_DIM",
    "WIFI_CUE_DIM",
    "bayesian_inverse_variance_fusion",
    "compute_visual_quality_cues",
    "compute_wifi_quality_cues",
]
