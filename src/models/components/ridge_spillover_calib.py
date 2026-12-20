import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.data.causal_calib_datamodule import compute_zone_split, to_native_python

VALID_MODES = ("pure_physics", "bounded_residual", "ratecount_static", "blackbox_mlp")
VALID_ENCODER_TYPES = ("cnn", "raw_pool")
GRID_H = 35
GRID_W = 20


def closed_form_ridge_alpha(
    vis_masses: torch.Tensor,
    vis_preds: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float,
    lambda_r: torch.Tensor,
    alpha_0: torch.Tensor,
    alpha_min: float,
    alpha_max: float,
) -> torch.Tensor:
    """Differentiable causal closed-form ridge calibration scalar ``alpha_t``.

    Args:
        vis_masses: ``(B, L, K)`` effective visible-zone WiFi masses ``g_v * w_{tau, v}``.
        vis_preds: ``(B, L, K)`` frozen visible-camera counts ``y_hat^vis_{tau, v}``.
        valid_mask: ``(B, L)`` float mask where ``1.0`` marks valid in-block slots.
        gamma: Exponential temporal decay factor in ``(0, 1]``.
        lambda_r: Positive ridge regularization scalar tensor.
        alpha_0: Positive prior calibration ratio scalar tensor.
        alpha_min: Lower clamp bound.
        alpha_max: Upper clamp bound.

    Returns:
        ``alpha_t`` tensor shaped ``(B,)``.
    """
    seq_len = vis_masses.shape[1]
    exponents = torch.arange(
        seq_len - 1, -1, -1, device=vis_masses.device, dtype=vis_masses.dtype
    )
    exp_weights = torch.pow(
        torch.tensor(float(gamma), device=vis_masses.device, dtype=vis_masses.dtype),
        exponents,
    )  # (L,)
    omega = exp_weights.unsqueeze(0) * valid_mask.to(vis_masses.dtype)  # (B, L)
    omega_exp = omega.unsqueeze(-1)  # (B, L, 1)

    num = (omega_exp * vis_masses * vis_preds).sum(dim=(1, 2)) + lambda_r * alpha_0
    den = (omega_exp * vis_masses * vis_masses).sum(dim=(1, 2)) + lambda_r
    alpha = num / den
    return torch.clamp(alpha, min=float(alpha_min), max=float(alpha_max))


def compute_tv_loss(masks: torch.Tensor) -> torch.Tensor:
    """Anisotropic total variation smoothness loss over spatial masks ``(C, H, W)``."""
    dh = torch.abs(masks[:, 1:, :] - masks[:, :-1, :]).mean()
    dw = torch.abs(masks[:, :, 1:] - masks[:, :, :-1]).mean()
    return dh + dw


def compute_entropy_loss(masks: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean pixel-wise Shannon entropy across channels for simplex masks ``(C, H, W)``."""
    return (-(masks * torch.log(masks.clamp_min(eps))).sum(dim=0)).mean()


class NonNegativeDensityEncoder(nn.Module):
    """Maps WiFi density maps ``(N, 1, 140, 80)`` to non-negative ``(N, 1, 35, 20)`` fields."""

    def __init__(
        self,
        encoder_type: str = "cnn",
        feat_channels: int = 16,
        need_feat_proj: bool = False,
    ) -> None:
        super().__init__()
        if encoder_type not in VALID_ENCODER_TYPES:
            raise ValueError(
                f"Invalid encoder_type '{encoder_type}'. Expected one of {VALID_ENCODER_TYPES}."
            )
        self.encoder_type = str(encoder_type)
        self.feat_channels = int(feat_channels)

        if self.encoder_type == "cnn":
            self.stem = nn.Sequential(
                nn.Conv2d(1, self.feat_channels, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, self.feat_channels),
                nn.GELU(),
                nn.Conv2d(
                    self.feat_channels, self.feat_channels, kernel_size=3, stride=2, padding=1
                ),
                nn.GroupNorm(4, self.feat_channels),
                nn.GELU(),
            )
            self.head = nn.Sequential(
                nn.Conv2d(self.feat_channels, 1, kernel_size=1),
                nn.Softplus(),
            )
            self.feat_proj = None
        else:
            self.stem = None
            self.head = None
            self.pool = nn.AvgPool2d(kernel_size=4, stride=4)
            self.feat_proj = (
                nn.Conv2d(1, self.feat_channels, kernel_size=1) if need_feat_proj else None
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_type == "cnn":
            assert self.stem is not None and self.head is not None
            feat = self.stem(x)
            density = self.head(feat)
            return density, feat
        density = self.pool(F.relu(x))
        if self.feat_proj is not None:
            feat = self.feat_proj(density)
        else:
            feat = density.expand(-1, self.feat_channels, -1, -1)
        return density, feat


class SpilloverRidgeCalibNet(nn.Module):
    """Spillover-decoupled simplex decomposition + differentiable causal ridge calibration."""

    def __init__(
        self,
        mode: str = "pure_physics",
        encoder_type: str = "cnn",
        use_spillover_sink: bool = True,
        use_zone_gain: bool = True,
        learn_ridge_params: bool = True,
        visible_residual: bool = False,
        visible_res_max: float = 0.5,
        delta_max: float = 0.25,
        gamma: float = 0.9,
        init_lambda_r: float = 1.0,
        init_alpha_0: float = 1.0,
        alpha_min: float = 1e-4,
        alpha_max: float = 100.0,
        mask_temp: float = 1.0,
        mass_eps: float = 1e-6,
        fusion_video_scheme: int = 3,
        video_list: Sequence[int] = (3, 5, 4, 2, 1),
        output_size: int = 5,
        feat_channels: int = 16,
        res_hidden_dim: int = 32,
        blackbox_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Expected one of {VALID_MODES}.")
        if encoder_type not in VALID_ENCODER_TYPES:
            raise ValueError(
                f"Invalid encoder_type '{encoder_type}'. Expected one of {VALID_ENCODER_TYPES}."
            )
        if not (0.0 < float(gamma) <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if float(init_lambda_r) <= 0.0 or float(init_alpha_0) <= 0.0:
            raise ValueError("init_lambda_r and init_alpha_0 must be strictly positive.")
        if float(alpha_min) <= 0.0 or float(alpha_max) <= float(alpha_min):
            raise ValueError("Require 0 < alpha_min < alpha_max.")
        if float(mask_temp) <= 0.0:
            raise ValueError(f"mask_temp must be > 0, got {mask_temp}")
        if int(output_size) != 5:
            raise ValueError(f"Expected output_size == 5, got {output_size}")

        self.mode = str(mode)
        self.use_dynamic_alpha = self.mode not in ("ratecount_static", "blackbox_mlp")
        self.encoder_type = str(encoder_type)
        self.use_spillover_sink = bool(use_spillover_sink)
        self.use_zone_gain = bool(use_zone_gain)
        self.learn_ridge_params = bool(learn_ridge_params)
        self.visible_residual = bool(visible_residual)
        self.visible_res_max = float(visible_res_max)
        self.delta_max = float(delta_max)
        self.gamma = float(gamma)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.mask_temp = float(mask_temp)
        self.mass_eps = float(mass_eps)
        self.fusion_video_scheme = int(fusion_video_scheme)
        self.video_list: List[int] = [int(v) for v in to_native_python(list(video_list))]
        self.output_size = int(output_size)
        self.feat_channels = int(feat_channels)
        self.grid_h = GRID_H
        self.grid_w = GRID_W

        self.visible_cameras, self.seen_indices, self.unseen_indices = compute_zone_split(
            video_list=self.video_list,
            fusion_video_scheme=self.fusion_video_scheme,
            num_zones=self.output_size,
        )
        self.num_vis = len(self.seen_indices)
        self.num_blind = len(self.unseen_indices)

        self.num_masks = self.output_size + (1 if self.use_spillover_sink else 0)
        self.zone_offset = 1 if self.use_spillover_sink else 0

        self.encoder = NonNegativeDensityEncoder(
            encoder_type=self.encoder_type,
            feat_channels=self.feat_channels,
            need_feat_proj=(self.mode == "bounded_residual"),
        )

        # Learnable spatial simplex logits (6, 35, 20) with sink, or (5, 35, 20) without sink
        self.mask_logits = nn.Parameter(torch.zeros(self.num_masks, self.grid_h, self.grid_w))

        if self.use_zone_gain:
            self.zone_gain_logits = nn.Parameter(torch.zeros(self.output_size))
        else:
            self.register_parameter("zone_gain_logits", None)

        log_lam_init = torch.tensor(math.log(float(init_lambda_r)), dtype=torch.float32)
        log_a0_init = torch.tensor(math.log(float(init_alpha_0)), dtype=torch.float32)
        if self.learn_ridge_params:
            self.log_lambda_r = nn.Parameter(log_lam_init)
            self.log_alpha_0 = nn.Parameter(log_a0_init)
        else:
            self.register_buffer("log_lambda_r", log_lam_init)
            self.register_buffer("log_alpha_0", log_a0_init)

        # Mode-specific readout heads
        if self.mode == "bounded_residual" and self.num_blind > 0:
            self.residual_mlps = nn.ModuleList()
            for _ in range(self.num_blind):
                mlp = nn.Sequential(
                    nn.Linear(self.feat_channels + 1, int(res_hidden_dim)),
                    nn.GELU(),
                    nn.Linear(int(res_hidden_dim), 1),
                )
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
                self.residual_mlps.append(mlp)
        else:
            self.residual_mlps = None

        if self.mode == "blackbox_mlp" and self.num_blind > 0:
            in_dim = self.output_size + self.num_vis
            h_dim = int(blackbox_hidden_dim)
            self.blackbox_mlp = nn.Sequential(
                nn.Linear(in_dim, h_dim),
                nn.GELU(),
                nn.Linear(h_dim, h_dim),
                nn.GELU(),
                nn.Linear(h_dim, self.num_blind),
            )
        else:
            self.blackbox_mlp = None

        if self.visible_residual and self.num_vis > 0:
            self.vis_res_head = nn.Linear(2, 1)
            nn.init.zeros_(self.vis_res_head.weight)
            nn.init.zeros_(self.vis_res_head.bias)
        else:
            self.vis_res_head = None

    def get_masks(self) -> torch.Tensor:
        """Return pixel-wise simplex spatial masks shaped ``(C, 35, 20)``."""
        return torch.softmax(self.mask_logits / self.mask_temp, dim=0)

    def get_zone_gains(self) -> torch.Tensor:
        """Return strictly positive per-zone gains ``(5,)`` with mean visible gain == 1."""
        if not self.use_zone_gain or self.zone_gain_logits is None:
            return torch.ones(
                self.output_size,
                device=self.mask_logits.device,
                dtype=self.mask_logits.dtype,
            )
        raw_g = F.softplus(self.zone_gain_logits).clamp_min(self.mass_eps)
        if self.num_vis > 0:
            vis_mean = raw_g[self.seen_indices].mean().clamp_min(self.mass_eps)
            return raw_g / vis_mean
        return raw_g / raw_g.mean().clamp_min(self.mass_eps)

    def get_ridge_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return positive ``(lambda_r, alpha_0)`` safely clamped in log space."""
        lambda_r = torch.exp(torch.clamp(self.log_lambda_r, min=-20.0, max=20.0))
        alpha_0 = torch.exp(torch.clamp(self.log_alpha_0, min=-20.0, max=20.0))
        return lambda_r, alpha_0

    def forward(
        self,
        wifi_window: torch.Tensor,
        vis_preds_window: torch.Tensor,
        window_valid_mask: Optional[torch.Tensor] = None,
        window_timestamps: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run forward pass on causal windows.

        Args:
            wifi_window: ``(B, L, 1, 140, 80)`` float32 WiFi density window.
            vis_preds_window: ``(B, L, K)`` float32 frozen visible-camera counts.
            window_valid_mask: Optional ``(B, L)`` float32 valid-slot mask (defaults to all ones).
            window_timestamps: Optional ``(B, L)`` int64 physical timestamps for safe
                ``|alpha_t - alpha_{t-1}|`` computation.
        """
        if wifi_window.ndim != 5:
            raise ValueError(
                f"Expected wifi_window shaped (B, L, 1, 140, 80), got {tuple(wifi_window.shape)}"
            )
        bsz, seq_len = wifi_window.shape[:2]
        if vis_preds_window.shape != (bsz, seq_len, self.num_vis):
            raise ValueError(
                f"Expected vis_preds_window shaped {(bsz, seq_len, self.num_vis)}, "
                f"got {tuple(vis_preds_window.shape)}"
            )

        if window_valid_mask is None:
            valid_mask = torch.ones((bsz, seq_len), device=wifi_window.device, dtype=wifi_window.dtype)
        else:
            valid_mask = window_valid_mask.to(device=wifi_window.device, dtype=wifi_window.dtype)

        # Encode all frames in the causal window in a single batched pass
        flat_wifi = wifi_window.reshape(bsz * seq_len, *wifi_window.shape[2:])
        flat_density, flat_feat = self.encoder(flat_wifi)
        density = flat_density.reshape(bsz, seq_len, self.grid_h, self.grid_w)
        feat_t = flat_feat.reshape(bsz, seq_len, self.feat_channels, self.grid_h, self.grid_w)[:, -1]

        masks = self.get_masks()  # (C, 35, 20)
        raw_masses = torch.einsum("blhw,chw->blc", density, masks)  # (B, L, C)
        zone_masses = raw_masses + self.mass_eps  # (B, L, C)
        zone_masses_5 = zone_masses[..., self.zone_offset : self.zone_offset + self.output_size]

        gains = self.get_zone_gains()  # (5,)
        lambda_r, alpha_0 = self.get_ridge_params()

        gains_vis = gains[self.seen_indices]  # (K,)
        gains_blind = gains[self.unseen_indices]  # (U,)
        eff_vis_masses = zone_masses_5[..., self.seen_indices] * gains_vis.view(1, 1, -1)

        # Dynamic or static calibration scalar alpha_t
        if self.mode == "ratecount_static":
            alpha_t = torch.clamp(alpha_0, min=self.alpha_min, max=self.alpha_max).expand(bsz)
            alpha_smooth_loss = wifi_window.new_tensor(0.0)
        elif self.mode == "blackbox_mlp":
            alpha_t = wifi_window.new_zeros((bsz,))
            alpha_smooth_loss = wifi_window.new_tensor(0.0)
        else:
            alpha_t = closed_form_ridge_alpha(
                vis_masses=eff_vis_masses,
                vis_preds=vis_preds_window,
                valid_mask=valid_mask,
                gamma=self.gamma,
                lambda_r=lambda_r,
                alpha_0=alpha_0,
                alpha_min=self.alpha_min,
                alpha_max=self.alpha_max,
            )
            if seq_len >= 2:
                alpha_prev = closed_form_ridge_alpha(
                    vis_masses=eff_vis_masses[:, :-1, :],
                    vis_preds=vis_preds_window[:, :-1, :],
                    valid_mask=valid_mask[:, :-1],
                    gamma=self.gamma,
                    lambda_r=lambda_r,
                    alpha_0=alpha_0,
                    alpha_min=self.alpha_min,
                    alpha_max=self.alpha_max,
                )
                has_prev = valid_mask[:, -2] > 0.5
                if window_timestamps is not None:
                    has_prev = has_prev & (window_timestamps[:, -2] < window_timestamps[:, -1])
                if has_prev.any():
                    hp_f = has_prev.to(alpha_t.dtype)
                    alpha_smooth_loss = (
                        (alpha_t - alpha_prev).abs() * hp_f
                    ).sum() / hp_f.sum().clamp_min(1.0)
                else:
                    alpha_smooth_loss = wifi_window.new_tensor(0.0)
            else:
                alpha_smooth_loss = wifi_window.new_tensor(0.0)

        # Current-time (tau = t, slot = -1) quantities
        zone_masses_t = zone_masses[:, -1, :]  # (B, C)
        zone_masses_5_t = zone_masses_5[:, -1, :]  # (B, 5)
        vis_preds_t = vis_preds_window[:, -1, :]  # (B, K)

        # Wireless-only visible estimate (used for mask localization L1 loss)
        if self.mode == "blackbox_mlp":
            vis_scale = torch.clamp(alpha_0, min=self.alpha_min, max=self.alpha_max)
            vis_wifi_preds = vis_scale * zone_masses_5_t[:, self.seen_indices] * gains_vis.view(1, -1)
        else:
            vis_wifi_preds = (
                alpha_t.unsqueeze(-1)
                * zone_masses_5_t[:, self.seen_indices]
                * gains_vis.view(1, -1)
            )

        # Compute zone-pooled features h_{t, z} for bounded_residual
        masks_5 = masks[self.zone_offset : self.zone_offset + self.output_size]  # (5, 35, 20)
        mask_norm = masks_5 / masks_5.sum(dim=(-2, -1), keepdim=True).clamp_min(self.mass_eps)
        zone_feats_t = torch.einsum("bdhw,zhw->bzd", feat_t, mask_norm)  # (B, 5, feat_channels)

        # Assemble 5-zone predictions
        preds = wifi_window.new_zeros((bsz, self.output_size))

        # Visible zones
        if self.num_vis > 0:
            if self.vis_res_head is not None:
                res_in = torch.stack([vis_wifi_preds, vis_preds_t], dim=-1)  # (B, K, 2)
                vis_out = vis_preds_t + self.visible_res_max * torch.tanh(
                    self.vis_res_head(res_in).squeeze(-1)
                )
            else:
                vis_out = vis_preds_t
            preds[:, self.seen_indices] = vis_out

        # Blind zones
        if self.num_blind > 0:
            if self.mode in ("pure_physics", "ratecount_static"):
                blind_out = (
                    alpha_t.unsqueeze(-1)
                    * zone_masses_5_t[:, self.unseen_indices]
                    * gains_blind.view(1, -1)
                )
            elif self.mode == "bounded_residual":
                assert self.residual_mlps is not None
                base_blind = (
                    alpha_t.unsqueeze(-1)
                    * zone_masses_5_t[:, self.unseen_indices]
                    * gains_blind.view(1, -1)
                )
                alpha_col = alpha_t.unsqueeze(-1)
                mult_list: List[torch.Tensor] = []
                for idx_pos, z_idx in enumerate(self.unseen_indices):
                    h_in = torch.cat([zone_feats_t[:, z_idx, :], alpha_col], dim=-1)
                    delta = self.delta_max * torch.tanh(self.residual_mlps[idx_pos](h_in))
                    mult_list.append(1.0 + delta)
                mult = torch.cat(mult_list, dim=-1)
                blind_out = base_blind * mult
            else:
                assert self.blackbox_mlp is not None
                bb_in = torch.cat([zone_masses_5_t, vis_preds_t], dim=-1)
                blind_out = self.blackbox_mlp(bb_in)
            preds[:, self.unseen_indices] = blind_out

        # Spillover energy fraction at current timestep t
        if self.use_spillover_sink:
            total_mass_t = zone_masses_t.sum(dim=-1).clamp_min(self.mass_eps)
            spillover_frac = zone_masses_t[:, 0] / total_mass_t
        else:
            spillover_frac = wifi_window.new_zeros((bsz,))

        tv_loss = compute_tv_loss(masks)
        ent_loss = compute_entropy_loss(masks)

        return {
            "preds": preds,
            "vis_wifi_preds": vis_wifi_preds,
            "alpha_t": alpha_t,
            "zone_masses": zone_masses_t,
            "zone_masses_5": zone_masses_5_t,
            "masks": masks,
            "gains": gains,
            "spillover_frac": spillover_frac,
            "tv_loss": tv_loss,
            "ent_loss": ent_loss,
            "alpha_smooth_loss": alpha_smooth_loss,
            "lambda_r": lambda_r,
            "alpha_0": alpha_0,
        }
