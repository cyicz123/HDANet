"""Route 2 (PB-Distill) model architectures and zero-leakage guards.

Implements:
- ``PBDistillNet``: Compact shared spatial WiFi encoder (<0.25M params), zone spatial attention
  queries (6-channel simplex with background sink or per-zone spatial softmax), active-camera
  context encoder + closed-form visible scale anchor, zone-shared blind predictor
  (multiplicative or direct MLP), leave-one-camera-out pseudo-blind training, and Free-Lunch
  visual feature distillation into frozen Protocol B ``DetectionResNet34`` features.
  Supports both Mode A (``blind_label_frac > 0``) and strict zero-label Mode B
  (``blind_label_frac == 0.0``).
- ``WiFiOnlyLowLabelNet``: Matched compact WiFi CNN trained directly on visible (100%) +
  masked blind (k%) counts with no pseudo-blind sharing or visual distillation.
- ``HDANetLowLabelNet``: Faithful 3V HDANet topology trained with masked blind-zone loss and
  strict zero-leakage scratch WiFi backbone (never loads B0 weights when ``blind_label_frac < 1.0``).
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.data.label_budget_datamodule import (
    resolve_zone_split,
    to_native,
    validate_blind_label_frac,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.pretrained_utils import (
    _AuthorCompatPickleModule,
    _resolve_video_ckpt_path,
    freeze_module,
    unpack_checkpoint_state_dict,
)

log = logging.getLogger(__name__)

VALID_METHOD_VARIANTS: Tuple[str, ...] = (
    "pb_distill",
    "pb_no_distill",
    "pb_no_context",
    "wifi_only_lowlabel",
    "hdanet_lowlabel",
    "ratecount_zero_label",
    "ratecount_uniform_approx",
)

VALID_MASK_MODES: Tuple[str, ...] = ("simplex", "spatial_softmax")
VALID_PREDICTOR_TYPES: Tuple[str, ...] = ("multiplicative", "direct_mlp")

_FORBIDDEN_FULL_5ZONE_WIFI_NAMES = frozenset(
    {
        "wifi_lenet_sa_proto_b.pth",
        "wifi_lenet5_sa.pth",
        "wifi-lenet-self_attention.pth",
    }
)


def compute_pair_cancel_metrics(
    u_mae: float,
    d_mae: float,
    s_mae: float,
    t_mae: float,
) -> Dict[str, float]:
    """Compute pair-aware blind error cancellation ``100 * (D - U) / D`` and full-scene cancellation.

    When ``D == 0`` (or ``S == 0``), returns ``0.0`` for the corresponding ratio/percentage.
    """
    u_f = float(u_mae)
    d_f = float(d_mae)
    s_f = float(s_mae)
    t_f = float(t_mae)
    cancel_ratio = float((d_f - u_f) / d_f) if d_f > 0.0 else 0.0
    scene_cancel_ratio = float((s_f - t_f) / s_f) if s_f > 0.0 else 0.0
    return {
        "cancel_ratio": cancel_ratio,
        "cancel_pct": float(100.0 * cancel_ratio),
        "scene_cancel_ratio": scene_cancel_ratio,
        "scene_cancel_pct": float(100.0 * scene_cancel_ratio),
    }


def load_protocol_b_checkpoint_safe(
    ckpt_path: str,
    expected_split_protocol: Optional[str] = "contiguous_guard",
    require_visible_only_scope: bool = False,
) -> Any:
    """Load a Protocol B checkpoint ONCE preferring ``weights_only=True``.

    If ``weights_only=True`` fails due to legacy pickle globals in pre-existing local Protocol B
    weights (e.g. older Lightning checkpoints on A100), emits an explicit warning and falls back
    once to ``weights_only=False`` with ``_AuthorCompatPickleModule``. Protocol and scope metadata
    are then strictly verified on the single loaded object.
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError) as exc:
        msg = (
            f"weights_only=True failed for Protocol B checkpoint {ckpt_path!r} ({exc}); "
            "falling back ONCE to weights_only=False for legacy trusted local checkpoint."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        log.warning(msg)
        ckpt = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
            pickle_module=_AuthorCompatPickleModule,
        )

    if expected_split_protocol:
        actual_protocol = ckpt.get("split_protocol") if isinstance(ckpt, dict) else None
        if actual_protocol != expected_split_protocol:
            raise RuntimeError(
                f"Split protocol mismatch for checkpoint {ckpt_path!r}: "
                f"expected split_protocol={expected_split_protocol!r}, got {actual_protocol!r}."
            )

    if require_visible_only_scope:
        embedded_scope = ckpt.get("pretrained_scope") if isinstance(ckpt, dict) else None
        if embedded_scope != "visible_only":
            raise ValueError(
                f"Zero-leakage guard: checkpoint {ckpt_path!r} does not declare "
                f"pretrained_scope='visible_only' (got {embedded_scope!r})."
            )

    return ckpt


def _apply_checkpoint_state_dict(
    module: nn.Module,
    ckpt: Any,
    ckpt_path: str,
    required_prefixes: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Apply state_dict from an already-loaded checkpoint object with shape & prefix checks."""
    raw_sd = unpack_checkpoint_state_dict(ckpt, ckpt_path=ckpt_path)
    module_sd = module.state_dict()
    shape_mismatches = []
    for k, v in raw_sd.items():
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
    missing_keys, unexpected_keys = module.load_state_dict(raw_sd, strict=False)
    if required_prefixes:
        empty_prefixes = [p for p in required_prefixes if not any(k.startswith(p) for k in module_sd)]
        if empty_prefixes:
            raise RuntimeError(
                f"Required prefixes {empty_prefixes} do not match any keys in {module.__class__.__name__}"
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


def assert_no_leaked_wifi_checkpoint(
    wifi_pretrained_path: Optional[str],
    blind_label_frac: float,
    wifi_pretrained_scope: Optional[str] = None,
) -> None:
    """Refuse any full-5-zone / B0 / legacy WiFi checkpoint when ``blind_label_frac < 1.0``."""
    frac = validate_blind_label_frac(blind_label_frac)
    if frac >= 1.0 or not wifi_pretrained_path:
        return

    path_str = str(wifi_pretrained_path)
    base = os.path.basename(path_str)
    if base in _FORBIDDEN_FULL_5ZONE_WIFI_NAMES:
        raise ValueError(
            f"Zero-leakage guard: refusing full-5-zone/legacy WiFi checkpoint {path_str!r} "
            f"when blind_label_frac={frac} < 1.0. Train the WiFi encoder from scratch or pass "
            "an explicit visible-only checkpoint."
        )

    if wifi_pretrained_scope != "visible_only":
        raise ValueError(
            f"Zero-leakage guard: refusing WiFi checkpoint {path_str!r} when "
            f"blind_label_frac={frac} < 1.0 (wifi_pretrained_scope={wifi_pretrained_scope!r} != "
            "'visible_only'). Full-5-zone pretrained WiFi weights (e.g. B0) would leak blind labels."
        )

    # If the file exists locally, verify its embedded metadata via safe single-load helper.
    if os.path.exists(path_str):
        load_protocol_b_checkpoint_safe(
            path_str,
            expected_split_protocol=None,
            require_visible_only_scope=True,
        )


def _masked_blind_l1_loss(
    preds_blind: torch.Tensor,
    targets_blind: torch.Tensor,
    blind_label_mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Compute exact masked L1 blind loss via boolean row indexing (zero unmasked read).

    Returns ``(loss_tensor, num_active_samples)``. When no sample in the batch has
    ``mask == 1``, returns exact scalar ``0.0`` without reading ``targets_blind``.
    """
    active = blind_label_mask.reshape(-1) > 0.5
    n_active = int(active.sum().item())
    if n_active == 0:
        return preds_blind.new_tensor(0.0), 0
    diff_sum = torch.abs(preds_blind[active] - targets_blind[active]).sum()
    denom = preds_blind.new_tensor(float(n_active) + 1e-6)
    return diff_sum / denom, n_active


def _build_visible_video_backbones(
    video_config: Optional[Dict[str, Any]],
    visible_zones: Sequence[int],
    allow_random_video_init: bool = False,
) -> nn.ModuleList:
    """Instantiate and freeze per-camera ``DetectionResNet34`` backbones for ``visible_zones``."""
    vcfg = to_native(video_config) if video_config is not None else {}
    pretrained_list = vcfg.get("pretrained_list")
    use_attention = bool(vcfg.get("use_attention", True))
    expected_proto = vcfg.get("expected_split_protocol", "contiguous_guard")

    if pretrained_list:
        if expected_proto != "contiguous_guard":
            raise ValueError(
                "Route 2 requires video_config.expected_split_protocol='contiguous_guard', "
                f"got {expected_proto!r}."
            )
        base_prefixes = ("conv1.", "conv2.", "conv3.", "conv4.", "conv5.")
        required_prefixes = (*base_prefixes, "tse5.") if use_attention else base_prefixes
        models = nn.ModuleList()
        for cam_id in visible_zones:
            ckpt_path = _resolve_video_ckpt_path(
                list(pretrained_list),
                int(cam_id),
                expected_split_protocol="contiguous_guard",
            )
            ckpt = load_protocol_b_checkpoint_safe(
                ckpt_path,
                expected_split_protocol="contiguous_guard",
                require_visible_only_scope=False,
            )
            resnet = DetectionResNet34(output_size=1, use_attention=use_attention)
            _apply_checkpoint_state_dict(resnet, ckpt, ckpt_path, required_prefixes=required_prefixes)
            freeze_module(resnet)
            models.append(resnet)
        return models

    if not allow_random_video_init:
        raise ValueError(
            "video_config.pretrained_list is required for Protocol B visible cameras "
            "(pass allow_random_video_init=True only for synthetic unit tests)."
        )

    models = nn.ModuleList()
    for _ in visible_zones:
        resnet = DetectionResNet34(output_size=1, use_attention=use_attention)
        freeze_module(resnet)
        models.append(resnet)
    return models


class SharedSpatialWiFiEncoder(nn.Module):
    """Compact shared 2D CNN WiFi encoder (<0.25M params).

    Maps ``(B, 1, 140, 80)`` -> ``(F_w, rho_w)`` where:
    - ``F_w``: ``(B, D_w, 17, 10)`` spatial feature map
    - ``rho_w``: ``(B, 1, 17, 10)`` non-negative spatial density map via ``softplus(conv1x1(F_w))``
    """

    def __init__(self, feature_dim: int = 64, spatial_size: Tuple[int, int] = (17, 10)) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.spatial_size = (int(spatial_size[0]), int(spatial_size[1]))

        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, self.feature_dim, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, self.feature_dim),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(self.spatial_size)
        self.density_head = nn.Conv2d(self.feature_dim, 1, kernel_size=1)

    def forward(self, wifi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(self.backbone(wifi))  # (B, D_w, 17, 10)
        rho = F.softplus(self.density_head(feat))  # (B, 1, 17, 10)
        return feat, rho


class PBDistillNet(nn.Module):
    """Zone-shared Pseudo-Blind Distillation network (Mode A & Mode B).

    Supports variants:
    - ``pb_distill``: full method (active context + leave-one-out + visual feature distillation)
    - ``pb_no_distill``: disables visual feature distillation (``lambda_distill = 0.0``)
    - ``pb_no_context``: disables active-camera context encoder and ``alpha_active`` anchor
    """

    def __init__(
        self,
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        method_variant: str = "pb_distill",
        wifi_feature_dim: int = 64,
        context_dim: int = 64,
        predictor_hidden_dim: int = 128,
        predictor_type: str = "multiplicative",
        mask_mode: str = "simplex",
        spatial_size: Sequence[int] = (17, 10),
        video_config: Optional[Dict[str, Any]] = None,
        wifi_config: Optional[Dict[str, Any]] = None,
        use_vis_residual: bool = False,
        allow_random_video_init: bool = False,
    ) -> None:
        super().__init__()
        if method_variant not in ("pb_distill", "pb_no_distill", "pb_no_context"):
            raise ValueError(
                f"PBDistillNet only supports pb_distill / pb_no_distill / pb_no_context, "
                f"got {method_variant!r}."
            )
        if predictor_type not in VALID_PREDICTOR_TYPES:
            raise ValueError(
                f"Invalid predictor_type={predictor_type!r}. Expected one of {VALID_PREDICTOR_TYPES}."
            )
        if mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"Invalid mask_mode={mask_mode!r}. Expected one of {VALID_MASK_MODES}.")

        frac = validate_blind_label_frac(blind_label_frac)
        bp_resolved, vis_resolved = resolve_zone_split(blind_pair, visible_zones)

        # Enforce zero-leakage guard on optional WiFi checkpoint config.
        wcfg = to_native(wifi_config) if wifi_config is not None else {}
        wifi_ckpt_path = wcfg.get("pretrained_path")
        wifi_ckpt_scope = wcfg.get("pretrained_scope")
        assert_no_leaked_wifi_checkpoint(wifi_ckpt_path, frac, wifi_ckpt_scope)

        self.blind_pair: List[int] = bp_resolved
        self.visible_zones: List[int] = vis_resolved
        self.blind_indices: List[int] = [z - 1 for z in bp_resolved]
        self.visible_indices: List[int] = [z - 1 for z in vis_resolved]
        self.zone_to_vis_slot: Dict[int, int] = {z: i for i, z in enumerate(vis_resolved)}
        self.blind_label_frac: float = float(frac)
        self.is_zero_label: bool = frac == 0.0
        self.method_variant: str = str(method_variant)
        self.use_context: bool = method_variant != "pb_no_context"
        self.predictor_type: str = str(predictor_type)
        self.mask_mode: str = str(mask_mode)
        self.use_vis_residual: bool = bool(use_vis_residual)
        self.output_size: int = 5
        self.wifi_feature_dim: int = int(wifi_feature_dim)
        self.context_dim: int = int(context_dim)
        sp_native = [int(x) for x in to_native(spatial_size)]
        self.spatial_size: Tuple[int, int] = (sp_native[0], sp_native[1])

        # Record metadata for contract checking.
        self._wifi_pretrained_path = wifi_ckpt_path
        self._wifi_pretrained_scope = wifi_ckpt_scope
        vcfg_native = to_native(video_config) if video_config is not None else {}
        self._video_pretrained_list = list(vcfg_native.get("pretrained_list") or [])
        self._video_expected_split_protocol = vcfg_native.get(
            "expected_split_protocol", "contiguous_guard"
        )

        # 1. Frozen visible camera backbones (strictly visible_zones only; zero blind cameras).
        self.resnet_models = _build_visible_video_backbones(
            video_config=vcfg_native,
            visible_zones=self.visible_zones,
            allow_random_video_init=allow_random_video_init,
        )
        if self.use_vis_residual:
            self.vis_residual = nn.Parameter(torch.zeros(len(self.visible_zones)))
        else:
            self.register_parameter("vis_residual", None)

        # 2. Compact shared spatial WiFi encoder E_w (trained from scratch!).
        self.wifi_encoder = SharedSpatialWiFiEncoder(
            feature_dim=self.wifi_feature_dim,
            spatial_size=self.spatial_size,
        )
        if wifi_ckpt_path:
            ckpt = load_protocol_b_checkpoint_safe(
                str(wifi_ckpt_path),
                expected_split_protocol=wcfg.get("expected_split_protocol", "contiguous_guard"),
                require_visible_only_scope=(frac < 1.0),
            )
            _apply_checkpoint_state_dict(
                self.wifi_encoder,
                ckpt,
                str(wifi_ckpt_path),
                required_prefixes=("backbone.", "density_head."),
            )

        # 3. Zone spatial attention query logits.
        h_w, w_w = self.spatial_size
        if self.is_zero_label:
            # Mode B: NEVER allocate blind-zone query logits! Only visible + optional bg sink.
            n_ch = (1 + len(self.visible_zones)) if self.mask_mode == "simplex" else len(self.visible_zones)
        else:
            # Mode A: 6-channel simplex (bg sink + zones 1..5) or 5-channel spatial softmax.
            n_ch = 6 if self.mask_mode == "simplex" else 5
        self.query_logits = nn.Parameter(torch.zeros(n_ch, h_w, w_w))

        # 4. Permutation-invariant active-camera context encoder ctx(V_active).
        self.cam_context_encoder = nn.Sequential(
            nn.Linear(self.wifi_feature_dim + 2, self.context_dim),
            nn.GELU(),
            nn.Linear(self.context_dim, self.context_dim),
        )

        # 5. Zone-shared blind count predictor h_theta (shared across ALL 5 zones!).
        if self.predictor_type == "multiplicative":
            self.blind_mlp = nn.Sequential(
                nn.Linear(self.wifi_feature_dim + self.context_dim, int(predictor_hidden_dim)),
                nn.GELU(),
                nn.Linear(int(predictor_hidden_dim), 1),
            )
        else:
            self.blind_mlp = nn.Sequential(
                nn.Linear(self.wifi_feature_dim + 1 + self.context_dim, int(predictor_hidden_dim)),
                nn.GELU(),
                nn.Linear(int(predictor_hidden_dim), 1),
            )

        # 6. Training-only Free-Lunch visual feature distillation projector (512-d).
        self.distill_proj = nn.Sequential(
            nn.Linear(self.wifi_feature_dim + self.context_dim, 256),
            nn.GELU(),
            nn.Linear(256, 512),
        )

    def train(self, mode: bool = True) -> "PBDistillNet":
        """Keep all frozen visible DetectionResNet34 backbones locked in eval mode."""
        super().train(mode)
        for resnet in self.resnet_models:
            resnet.eval()
        return self

    def get_spatial_masks(self) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        """Compute spatial masks ``(zone_masks_dict, complement_mask)`` each shaped ``(H_w, W_w)``.

        - Mode A + simplex: ``softmax(query_logits, dim=0)``; ``zone_masks[z] = M[z]`` for ``z=1..5``,
          ``complement_mask = M[0]`` (background sink).
        - Mode A + spatial_softmax: per-zone ``softmax(A_z)`` over ``H_w*W_w``; ``complement_mask``
          is zero tensor (unused in Mode A).
        - Mode B + simplex: ``softmax(query_logits, dim=0)``; ``zone_masks[v] = M[1+slot]`` for
          ``v in visible_zones``, ``complement_mask = M[0] = 1 - sum_{v in V} M_v``.
        - Mode B + spatial_softmax: per-zone ``softmax(A_slot)``; ``complement_mask`` is clamped
          normalized residual ``clamp(1 - sum_v (M_v / max(M_v)), 0, 1)``.
        """
        h_w, w_w = self.spatial_size
        zone_masks: Dict[int, torch.Tensor] = {}
        if self.mask_mode == "simplex":
            probs = torch.softmax(self.query_logits, dim=0)
            comp = probs[0]
            if self.is_zero_label:
                for slot, z in enumerate(self.visible_zones):
                    zone_masks[z] = probs[1 + slot]
            else:
                for z in range(1, 6):
                    zone_masks[z] = probs[z]
            return zone_masks, comp

        # spatial_softmax
        flat_probs = torch.softmax(self.query_logits.view(self.query_logits.shape[0], -1), dim=-1)
        probs = flat_probs.view(-1, h_w, w_w)
        if self.is_zero_label:
            vis_stack = []
            for slot, z in enumerate(self.visible_zones):
                m_z = probs[slot]
                zone_masks[z] = m_z
                vis_stack.append(m_z / (m_z.detach().amax() + 1e-6))
            comp = (1.0 - torch.stack(vis_stack, dim=0).sum(dim=0)).clamp(min=0.0)
            return zone_masks, comp

        for z in range(1, 6):
            zone_masks[z] = probs[z - 1]
        comp = probs.new_zeros((h_w, w_w))
        return zone_masks, comp

    def _pool_mask(
        self, feat_w: torch.Tensor, rho_w: torch.Tensor, mask_hw: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool spatial WiFi embedding ``(B, D_w)`` and non-negative mass ``(B,)``."""
        m = mask_hw.view(1, 1, *self.spatial_size)
        e_z = (feat_w * m).sum(dim=(2, 3))
        m_z = (rho_w * m).sum(dim=(2, 3)).squeeze(1)
        return e_z, m_z

    def _extract_visible_outputs(self, video: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen visible camera backbones once -> ``(y_vis (B, V), f_vis (B, V, 512))``."""
        expected_ch = len(self.visible_zones) * 3
        if video.ndim != 4 or video.shape[1] != expected_ch:
            raise ValueError(
                f"Expected visible video tensor shape (B, {expected_ch}, H, W), got {tuple(video.shape)}"
            )
        y_list: List[torch.Tensor] = []
        f_list: List[torch.Tensor] = []
        with torch.no_grad():
            for slot, resnet in enumerate(self.resnet_models):
                cam_img = video[:, slot * 3 : (slot + 1) * 3, :, :]
                tokens = resnet.extract_features(cam_img)  # (B, 15, 512)
                feat_vec = resnet.avgpool(tokens.transpose(1, 2)).flatten(1)  # (B, 512)
                count_pred = resnet.fc(feat_vec).squeeze(-1)  # (B,)
                y_list.append(count_pred.detach())
                f_list.append(feat_vec.detach())
        y_vis = torch.stack(y_list, dim=1)
        f_vis = torch.stack(f_list, dim=1)
        if self.vis_residual is not None:
            y_vis = y_vis + self.vis_residual.unsqueeze(0)
        return y_vis, f_vis

    def _compute_context(
        self,
        e_vis_all: List[torch.Tensor],
        m_vis_all: List[torch.Tensor],
        y_vis: torch.Tensor,
        active_slots: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute permutation-invariant ``(c_ctx (B, D_c), alpha_active (B,))``."""
        bsz = y_vis.shape[0]
        dtype = y_vis.dtype
        device = y_vis.device
        if not self.use_context or len(active_slots) == 0:
            return (
                torch.zeros((bsz, self.context_dim), dtype=dtype, device=device),
                torch.ones((bsz,), dtype=dtype, device=device),
            )

        encoded_list: List[torch.Tensor] = []
        y_sum = torch.zeros((bsz,), dtype=dtype, device=device)
        m_sum = torch.zeros((bsz,), dtype=dtype, device=device)
        for slot in active_slots:
            y_s = y_vis[:, slot]
            m_s = m_vis_all[slot]
            e_s = e_vis_all[slot]
            x_s = torch.cat([e_s, m_s.unsqueeze(-1), y_s.unsqueeze(-1)], dim=-1)
            encoded_list.append(self.cam_context_encoder(x_s))
            y_sum = y_sum + F.relu(y_s)
            m_sum = m_sum + m_s
        c_ctx = torch.stack(encoded_list, dim=0).mean(dim=0)
        alpha = (y_sum + 1.0) / (m_sum + 1.0)
        return c_ctx, alpha

    def _predict_zone(
        self,
        e_z: torch.Tensor,
        m_z: torch.Tensor,
        c_ctx: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        if self.predictor_type == "multiplicative":
            delta = self.blind_mlp(torch.cat([e_z, c_ctx], dim=-1)).squeeze(-1)
            return alpha * m_z * F.softplus(1.0 + delta)
        raw = self.blind_mlp(torch.cat([e_z, m_z.unsqueeze(-1), c_ctx], dim=-1)).squeeze(-1)
        return F.softplus(raw)

    def forward_inference(self, wifi: torch.Tensor, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full inference using ONLY WiFi and visible cameras (zero blind camera access)."""
        feat_w, rho_w = self.wifi_encoder(wifi)
        zone_masks, comp_mask = self.get_spatial_masks()
        y_vis, _ = self._extract_visible_outputs(video)

        e_vis_all: List[torch.Tensor] = []
        m_vis_all: List[torch.Tensor] = []
        for z in self.visible_zones:
            e_z, m_z = self._pool_mask(feat_w, rho_w, zone_masks[z])
            e_vis_all.append(e_z)
            m_vis_all.append(m_z)

        all_vis_slots = list(range(len(self.visible_zones)))
        c_ctx, alpha = self._compute_context(e_vis_all, m_vis_all, y_vis, all_vis_slots)

        bsz = wifi.shape[0]
        preds = wifi.new_zeros((bsz, 5))
        for slot, z in enumerate(self.visible_zones):
            preds[:, z - 1] = y_vis[:, slot]

        if self.is_zero_label:
            e_comp, m_comp = self._pool_mask(feat_w, rho_w, comp_mask)
            u_hat = self._predict_zone(e_comp, m_comp, c_ctx, alpha)
            per_blind = u_hat / float(len(self.blind_pair))
            for u in self.blind_pair:
                preds[:, u - 1] = per_blind
            return {"preds": preds, "blind_sum_pred": u_hat, "alpha": alpha, "comp_mass": m_comp}

        blind_preds: List[torch.Tensor] = []
        for u in self.blind_pair:
            e_u, m_u = self._pool_mask(feat_w, rho_w, zone_masks[u])
            y_hat_u = self._predict_zone(e_u, m_u, c_ctx, alpha)
            preds[:, u - 1] = y_hat_u
            blind_preds.append(y_hat_u)
        blind_sum = torch.stack(blind_preds, dim=1).sum(dim=1)
        return {"preds": preds, "blind_sum_pred": blind_sum, "alpha": alpha}

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wifi, video = x
        return self.forward_inference(wifi, video)["preds"]

    def compute_training_losses(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
        blind_targets: torch.Tensor,
        blind_label_mask: torch.Tensor,
        pseudo_blind_slots: Sequence[int],
        lambda_distill: float = 0.5,
        lambda_blind: float = 1.0,
        lambda_mask_reg: float = 0.05,
    ) -> Dict[str, Any]:
        """Compute leave-one-camera-out pseudo-blind, distillation, masked blind, and mask reg losses."""
        if len(pseudo_blind_slots) == 0:
            raise ValueError("pseudo_blind_slots must be non-empty.")

        feat_w, rho_w = self.wifi_encoder(wifi)
        zone_masks, _ = self.get_spatial_masks()
        y_vis, f_vis = self._extract_visible_outputs(video)

        e_vis_all: List[torch.Tensor] = []
        m_vis_all: List[torch.Tensor] = []
        for z in self.visible_zones:
            e_z, m_z = self._pool_mask(feat_w, rho_w, zone_masks[z])
            e_vis_all.append(e_z)
            m_vis_all.append(m_z)

        pb_cnt_losses: List[torch.Tensor] = []
        distill_losses: List[torch.Tensor] = []
        eff_lambda_distill = 0.0 if self.method_variant == "pb_no_distill" else float(lambda_distill)

        # Shared active visible context: exclude ALL pseudo-blind slots in this step so
        # multi-camera masking (e.g. num_pseudo_blind=2) never lets masked cameras see each other!
        masked_slot_set = {int(s) for s in pseudo_blind_slots}
        active_slots = [i for i in range(len(self.visible_zones)) if i not in masked_slot_set]
        if self.use_context and len(active_slots) == 0:
            raise ValueError(
                f"Cannot mask all {len(self.visible_zones)} visible cameras simultaneously "
                "when use_context=True."
            )
        c_ctx_pb, alpha_pb = self._compute_context(e_vis_all, m_vis_all, y_vis, active_slots)

        for k_slot in pseudo_blind_slots:
            e_k = e_vis_all[int(k_slot)]
            m_k = m_vis_all[int(k_slot)]
            y_hat_k = self._predict_zone(e_k, m_k, c_ctx_pb, alpha_pb)
            pb_cnt_losses.append(F.l1_loss(y_hat_k, visible_targets[:, int(k_slot)]))

            if eff_lambda_distill > 0.0:
                p_k = self.distill_proj(torch.cat([e_k, c_ctx_pb], dim=-1))
                cos = F.cosine_similarity(p_k, f_vis[:, int(k_slot)].detach(), dim=-1, eps=1e-8)
                distill_losses.append((1.0 - cos).mean())

        loss_pb_cnt = torch.stack(pb_cnt_losses).mean()
        if distill_losses:
            loss_distill = torch.stack(distill_losses).mean()
        else:
            loss_distill = wifi.new_tensor(0.0)

        # Masked blind-zone label loss (Mode A only; zero-leakage boolean row indexing).
        n_active = 0
        if self.is_zero_label:
            loss_blind = wifi.new_tensor(0.0)
        else:
            active = blind_label_mask.reshape(-1) > 0.5
            n_active = int(active.sum().item())
            if n_active == 0:
                loss_blind = wifi.new_tensor(0.0)
            else:
                all_vis_slots = list(range(len(self.visible_zones)))
                c_ctx_all, alpha_all = self._compute_context(e_vis_all, m_vis_all, y_vis, all_vis_slots)
                blind_preds_list = []
                for u in self.blind_pair:
                    e_u, m_u = self._pool_mask(feat_w, rho_w, zone_masks[u])
                    blind_preds_list.append(self._predict_zone(e_u, m_u, c_ctx_all, alpha_all))
                preds_blind = torch.stack(blind_preds_list, dim=1)
                loss_blind, n_active = _masked_blind_l1_loss(
                    preds_blind, blind_targets, blind_label_mask
                )

        # Mode B visible-mask area regularization (zero blind label dependency).
        if self.is_zero_label and float(lambda_mask_reg) > 0.0:
            target_area = 1.0 / 5.0
            area_pen = [
                (zone_masks[z].mean() - target_area) ** 2 for z in self.visible_zones
            ]
            loss_mask_reg = torch.stack(area_pen).mean()
        else:
            loss_mask_reg = wifi.new_tensor(0.0)

        total_loss = (
            loss_pb_cnt
            + eff_lambda_distill * loss_distill
            + float(lambda_blind) * loss_blind
            + float(lambda_mask_reg) * loss_mask_reg
        )
        return {
            "loss": total_loss,
            "loss_pb_cnt": loss_pb_cnt,
            "loss_distill": loss_distill,
            "loss_blind": loss_blind,
            "loss_mask_reg": loss_mask_reg,
            "num_active_blind": n_active,
        }

    @torch.no_grad()
    def compute_val_pseudo_blind_mae(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic leave-one-camera-out MAE strictly over visible zones ``V``."""
        feat_w, rho_w = self.wifi_encoder(wifi)
        zone_masks, _ = self.get_spatial_masks()
        y_vis, _ = self._extract_visible_outputs(video)

        e_vis_all: List[torch.Tensor] = []
        m_vis_all: List[torch.Tensor] = []
        for z in self.visible_zones:
            e_z, m_z = self._pool_mask(feat_w, rho_w, zone_masks[z])
            e_vis_all.append(e_z)
            m_vis_all.append(m_z)

        errs: List[torch.Tensor] = []
        for k_slot in range(len(self.visible_zones)):
            active_slots = [i for i in range(len(self.visible_zones)) if i != k_slot]
            c_ctx, alpha = self._compute_context(e_vis_all, m_vis_all, y_vis, active_slots)
            y_hat_k = self._predict_zone(e_vis_all[k_slot], m_vis_all[k_slot], c_ctx, alpha)
            errs.append(torch.abs(y_hat_k - visible_targets[:, k_slot]))
        return torch.stack(errs, dim=1).mean()

    def get_visible_union_mask_np(self, out_size: Optional[Tuple[int, int]] = None) -> Any:
        """Return detached numpy array ``sum_{v in V} M_v`` for zero-label static ratio baseline."""
        with torch.no_grad():
            zone_masks, _ = self.get_spatial_masks()
            vis_union = torch.stack([zone_masks[z] for z in self.visible_zones], dim=0).sum(dim=0)
            vis_union = vis_union.clamp(0.0, 1.0)
            if out_size is not None:
                vis_union = F.interpolate(
                    vis_union.view(1, 1, *self.spatial_size),
                    size=out_size,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
            return vis_union.detach().cpu().numpy()


class WiFiOnlyLowLabelNet(nn.Module):
    """Matched compact WiFi CNN baseline trained only on visible (100%) + masked blind (k%)."""

    def __init__(
        self,
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        wifi_feature_dim: int = 64,
        spatial_size: Sequence[int] = (17, 10),
        mask_mode: str = "simplex",
        wifi_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        frac = validate_blind_label_frac(blind_label_frac)
        bp_resolved, vis_resolved = resolve_zone_split(blind_pair, visible_zones)
        wcfg = to_native(wifi_config) if wifi_config is not None else {}
        assert_no_leaked_wifi_checkpoint(
            wcfg.get("pretrained_path"), frac, wcfg.get("pretrained_scope")
        )
        if mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"Invalid mask_mode={mask_mode!r}.")

        self.blind_pair: List[int] = bp_resolved
        self.visible_zones: List[int] = vis_resolved
        self.blind_indices: List[int] = [z - 1 for z in bp_resolved]
        self.visible_indices: List[int] = [z - 1 for z in vis_resolved]
        self.blind_label_frac: float = float(frac)
        self.method_variant: str = "wifi_only_lowlabel"
        self.mask_mode: str = str(mask_mode)
        self.output_size: int = 5
        self.wifi_feature_dim: int = int(wifi_feature_dim)
        sp_native = [int(x) for x in to_native(spatial_size)]
        self.spatial_size: Tuple[int, int] = (sp_native[0], sp_native[1])

        self._wifi_pretrained_path = wcfg.get("pretrained_path")
        self._wifi_pretrained_scope = wcfg.get("pretrained_scope")
        self._video_pretrained_list: List[str] = []
        self._video_expected_split_protocol = None

        self.wifi_encoder = SharedSpatialWiFiEncoder(
            feature_dim=self.wifi_feature_dim,
            spatial_size=self.spatial_size,
        )
        n_ch = 6 if self.mask_mode == "simplex" else 5
        self.query_logits = nn.Parameter(torch.zeros(n_ch, *self.spatial_size))
        self.zone_heads = nn.ModuleList(
            [nn.Linear(self.wifi_feature_dim + 1, 1) for _ in range(5)]
        )

    def forward_inference(
        self, wifi: torch.Tensor, video: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        del video
        feat_w, rho_w = self.wifi_encoder(wifi)
        h_w, w_w = self.spatial_size
        if self.mask_mode == "simplex":
            probs = torch.softmax(self.query_logits, dim=0)
            masks = [probs[z] for z in range(1, 6)]
        else:
            flat_probs = torch.softmax(self.query_logits.view(5, -1), dim=-1).view(5, h_w, w_w)
            masks = [flat_probs[z] for z in range(5)]

        preds_list = []
        for z_idx in range(5):
            m = masks[z_idx].view(1, 1, h_w, w_w)
            e_z = (feat_w * m).sum(dim=(2, 3))
            m_z = (rho_w * m).sum(dim=(2, 3))
            preds_list.append(F.softplus(self.zone_heads[z_idx](torch.cat([e_z, m_z], dim=-1))))
        preds = torch.cat(preds_list, dim=1)
        blind_sum = preds[:, self.blind_indices].sum(dim=1)
        return {"preds": preds, "blind_sum_pred": blind_sum}

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wifi, video = x
        return self.forward_inference(wifi, video)["preds"]

    def compute_training_losses(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
        blind_targets: torch.Tensor,
        blind_label_mask: torch.Tensor,
        lambda_blind: float = 1.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        preds = self.forward_inference(wifi, video)["preds"]
        loss_vis = F.l1_loss(preds[:, self.visible_indices], visible_targets)
        loss_blind, n_active = _masked_blind_l1_loss(
            preds[:, self.blind_indices], blind_targets, blind_label_mask
        )
        total = loss_vis + float(lambda_blind) * loss_blind
        return {
            "loss": total,
            "loss_pb_cnt": loss_vis,
            "loss_distill": wifi.new_tensor(0.0),
            "loss_blind": loss_blind,
            "loss_mask_reg": wifi.new_tensor(0.0),
            "num_active_blind": n_active,
        }

    @torch.no_grad()
    def compute_val_pseudo_blind_mae(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
    ) -> torch.Tensor:
        preds = self.forward_inference(wifi, video)["preds"]
        return torch.abs(preds[:, self.visible_indices] - visible_targets).mean()


class HDANetLowLabelNet(nn.Module):
    """Faithful 3V HDANet baseline with strict zero-leakage scratch WiFi backbone & masked blind loss."""

    def __init__(
        self,
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        video_config: Optional[Dict[str, Any]] = None,
        wifi_config: Optional[Dict[str, Any]] = None,
        allow_random_video_init: bool = False,
    ) -> None:
        super().__init__()
        frac = validate_blind_label_frac(blind_label_frac)
        bp_resolved, vis_resolved = resolve_zone_split(blind_pair, visible_zones)

        wcfg = to_native(wifi_config) if wifi_config is not None else {}
        wifi_ckpt_path = wcfg.get("pretrained_path")
        wifi_ckpt_scope = wcfg.get("pretrained_scope")
        assert_no_leaked_wifi_checkpoint(wifi_ckpt_path, frac, wifi_ckpt_scope)

        self.blind_pair: List[int] = bp_resolved
        self.visible_zones: List[int] = vis_resolved
        self.blind_indices: List[int] = [z - 1 for z in bp_resolved]
        self.visible_indices: List[int] = [z - 1 for z in vis_resolved]
        self.fusion_video_scheme: int = len(vis_resolved)
        self.video_list: List[int] = list(vis_resolved)
        self.blind_label_frac: float = float(frac)
        self.method_variant: str = "hdanet_lowlabel"
        self.output_size: int = 5

        self._wifi_pretrained_path = wifi_ckpt_path
        self._wifi_pretrained_scope = wifi_ckpt_scope
        vcfg_native = to_native(video_config) if video_config is not None else {}
        self._video_pretrained_list = list(vcfg_native.get("pretrained_list") or [])
        self._video_expected_split_protocol = vcfg_native.get(
            "expected_split_protocol", "contiguous_guard"
        )

        # Scratch WiFi backbone (never frozen full-5-zone B0 when blind_label_frac < 1.0).
        use_wifi_attn = bool(wcfg.get("use_attention", True))
        self.lenet = DetectionLeNet(output_size=5, use_attention=use_wifi_attn)
        if wifi_ckpt_path:
            required_prefixes = ("conv1.", "conv2.", "tse.") if use_wifi_attn else ("conv1.", "conv2.")
            ckpt = load_protocol_b_checkpoint_safe(
                str(wifi_ckpt_path),
                expected_split_protocol=wcfg.get("expected_split_protocol", "contiguous_guard"),
                require_visible_only_scope=(frac < 1.0),
            )
            _apply_checkpoint_state_dict(
                self.lenet,
                ckpt,
                str(wifi_ckpt_path),
                required_prefixes=required_prefixes,
            )

        # Frozen visible camera backbones.
        self.resnet_models = _build_visible_video_backbones(
            video_config=vcfg_native,
            visible_zones=self.visible_zones,
            allow_random_video_init=allow_random_video_init,
        )

        self.fcvideo_list = nn.ModuleList(
            [nn.Linear(512, 700) for _ in range(self.fusion_video_scheme)]
        )
        self.tsd_list = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=700, nhead=10, dim_feedforward=2048, batch_first=True
                )
                for _ in range(self.fusion_video_scheme)
            ]
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        fc1_in = (16 + self.fusion_video_scheme * 17) * 700
        self.fc1 = nn.Linear(fc1_in, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, 5)

    def train(self, mode: bool = True) -> "HDANetLowLabelNet":
        """Keep frozen visible DetectionResNet34 backbones locked in eval mode."""
        super().train(mode)
        for resnet in self.resnet_models:
            resnet.eval()
        return self

    def forward_inference(self, wifi: torch.Tensor, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        wifi_f = self.lenet.extract_features(wifi)  # (B, 16, 700)
        fusion_fs = wifi_f
        for i in range(self.fusion_video_scheme):
            cam_img = video[:, i * 3 : (i + 1) * 3, :, :]
            with torch.no_grad():
                v_raw = self.resnet_models[i].extract_features(cam_img).detach()
            v_proj = self.fcvideo_list[i](v_raw)
            decoded = self.tsd_list[i](wifi_f, v_proj)
            pooled = self.avgpool(v_proj.transpose(1, 2)).transpose(1, 2)
            fusion_fs = torch.cat([fusion_fs, decoded, pooled], dim=1)
        out = F.relu(self.fc1(fusion_fs.flatten(1)))
        out = F.relu(self.fc2(out))
        preds = self.fc3(out).contiguous()
        blind_sum = preds[:, self.blind_indices].sum(dim=1)
        return {"preds": preds, "blind_sum_pred": blind_sum}

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wifi, video = x
        return self.forward_inference(wifi, video)["preds"]

    def compute_training_losses(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
        blind_targets: torch.Tensor,
        blind_label_mask: torch.Tensor,
        lambda_blind: float = 1.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        preds = self.forward_inference(wifi, video)["preds"]
        loss_vis = F.l1_loss(preds[:, self.visible_indices], visible_targets)
        loss_blind, n_active = _masked_blind_l1_loss(
            preds[:, self.blind_indices], blind_targets, blind_label_mask
        )
        # Never add total-scene loss sum(S1..S5) when blind_label_frac < 1.0!
        total = loss_vis + float(lambda_blind) * loss_blind
        return {
            "loss": total,
            "loss_pb_cnt": loss_vis,
            "loss_distill": wifi.new_tensor(0.0),
            "loss_blind": loss_blind,
            "loss_mask_reg": wifi.new_tensor(0.0),
            "num_active_blind": n_active,
        }

    @torch.no_grad()
    def compute_val_pseudo_blind_mae(
        self,
        wifi: torch.Tensor,
        video: torch.Tensor,
        visible_targets: torch.Tensor,
    ) -> torch.Tensor:
        preds = self.forward_inference(wifi, video)["preds"]
        return torch.abs(preds[:, self.visible_indices] - visible_targets).mean()


def count_trainable_parameters(module: nn.Module) -> int:
    """Count trainable parameters in a module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
