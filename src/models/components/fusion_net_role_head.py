from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from src.models.components.fusion_net import _BaseFusionNet
from src.models.components.pretrained_utils import load_wifi_backbone


def _shared_mlp_param_count(in_dim: int, hidden: int, output_size: int) -> int:
    """Exact parameter count of the 2-hidden-layer shared control MLP."""
    h2 = hidden // 2
    return (in_dim * hidden + hidden) + (hidden * h2 + h2) + (h2 * output_size + output_size)


def compute_role_separated_head_params(
    d_model: int,
    head_hidden: int,
    num_seen: int,
    num_unseen: int,
) -> int:
    """Exact trainable parameter count unique to FusionNetRoleSeparated's heads/gates."""
    # Per visible camera: gate_scale (1) + vis_res_proj (d*d + d) + vis_head (d*h + h + h*1 + 1)
    per_seen = 1 + (d_model * d_model + d_model) + (d_model * head_hidden + head_hidden + head_hidden + 1)
    # Per unseen zone: blind_head (2d*h + h + h*1 + 1)
    per_unseen = (2 * d_model * head_hidden + head_hidden) + (head_hidden + 1)
    return num_seen * per_seen + num_unseen * per_unseen


def compute_matched_shared_hidden(
    in_dim: int,
    target_head_params: int,
    output_size: int,
    min_hidden: int = 8,
    max_hidden: int = 2048,
) -> int:
    """Choose an even hidden width matching ``target_head_params`` as closely as possible."""
    best_h = min_hidden
    best_diff = abs(_shared_mlp_param_count(in_dim, min_hidden, output_size) - target_head_params)
    for h in range(min_hidden, max_hidden + 1, 2):
        diff = abs(_shared_mlp_param_count(in_dim, h, output_size) - target_head_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h


class _BaseLightFusionNet(_BaseFusionNet):
    """Shared lightweight projection + Video=Q/WiFi=KV cross-attention trunk.

    Reuses ``_BaseFusionNet`` pretrained loading, Protocol B metadata tracking,
    and ``.eval()`` lock while omitting HDANet's legacy 512->700 ``fcvideo_list``.
    """

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        super().__init__()
        self._wifi_expected_split_protocol = wifi_config.get("expected_split_protocol")
        self._wifi_pretrained_path = wifi_config.get("pretrained_path")
        self.lenet, self._freeze_wifi = load_wifi_backbone(wifi_config, log=self.log)
        self._init_fusion_backbones(video_config=video_config, fusion_config=fusion_config)

        if not (1 <= self.fusion_video_scheme <= len(self.video_list)):
            raise ValueError(
                f"fusion_video_scheme={self.fusion_video_scheme} must be in [1, {len(self.video_list)}]"
            )
        if self.fusion_video_scheme > self.output_size:
            raise ValueError(
                f"fusion_video_scheme={self.fusion_video_scheme} exceeds output_size={self.output_size}"
            )

        self.input_cameras = [int(c) for c in self.video_list[: self.fusion_video_scheme]]
        self.seen_indices: List[int] = []
        for cam_id in self.input_cameras:
            if not (1 <= cam_id <= self.output_size):
                raise ValueError(
                    f"Camera id {cam_id} out of valid range [1, {self.output_size}]"
                )
            slot = cam_id - 1
            if slot in self.seen_indices:
                raise ValueError(f"Duplicate camera id {cam_id} in input_cameras {self.input_cameras}")
            self.seen_indices.append(slot)
        self.unseen_indices: List[int] = [
            z for z in range(self.output_size) if z not in self.seen_indices
        ]

        self.d_model = int(fusion_config.get("d_model", 256))
        self.nhead = int(fusion_config.get("nhead", 4))
        self.dropout = float(fusion_config.get("dropout", 0.1))
        self.head_hidden = int(fusion_config.get("head_hidden", 128))

        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )

        self.wifi_proj = nn.Linear(700, self.d_model)
        self.video_proj_list = nn.ModuleList(
            [nn.Linear(512, self.d_model) for _ in range(self.fusion_video_scheme)]
        )

        # Strictly Video=Q, WiFi=K/V cross-attention with Pre-LayerNorm per visible camera.
        self.vis_ln_q = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.fusion_video_scheme)]
        )
        self.vis_ln_kv = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.fusion_video_scheme)]
        )
        self.vis_xattn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=self.d_model,
                    num_heads=self.nhead,
                    dropout=self.dropout,
                    batch_first=True,
                )
                for _ in range(self.fusion_video_scheme)
            ]
        )

        # Blind-zone cross-attention (omitted cleanly when all zones are visible, e.g. 5V).
        if len(self.unseen_indices) > 0:
            self.blind_ln_q: Optional[nn.Module] = nn.LayerNorm(self.d_model)
            self.blind_ln_kv: Optional[nn.Module] = nn.LayerNorm(self.d_model)
            self.blind_xattn: Optional[nn.MultiheadAttention] = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=self.nhead,
                dropout=self.dropout,
                batch_first=True,
            )
        else:
            self.blind_ln_q = None
            self.blind_ln_kv = None
            self.blind_xattn = None

    def _extract_shared_features(
        self,
        wifi_data: torch.Tensor,
        video_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Run shared projections and Video=Q/WiFi=KV cross-attention branches."""
        wifi_raw = self.lenet.extract_features(wifi_data)  # [B, 16, 700]
        w_tokens = self.wifi_proj(wifi_raw)  # [B, 16, d_model]
        w_pool = w_tokens.mean(dim=1)  # [B, d_model]

        v_pools: List[torch.Tensor] = []
        r_list: List[torch.Tensor] = []
        for i in range(self.fusion_video_scheme):
            start_idx = i * 3
            end_idx = start_idx + 3
            cam_frames = video_data[:, start_idx:end_idx, :, :]
            v_raw = self.resnet_models[i].extract_features(cam_frames)  # [B, 15, 512]
            v_tokens = self.video_proj_list[i](v_raw)  # [B, 15, d_model]
            v_pools.append(v_tokens.mean(dim=1))  # [B, d_model]

            q = self.vis_ln_q[i](v_tokens)
            kv = self.vis_ln_kv[i](w_tokens)
            attn_out, _ = self.vis_xattn[i](q, kv, kv, need_weights=False)
            r_list.append(attn_out.mean(dim=1))  # [B, d_model]

        w_guided: Optional[torch.Tensor] = None
        if len(self.unseen_indices) > 0:
            assert self.blind_ln_q is not None
            assert self.blind_ln_kv is not None
            assert self.blind_xattn is not None
            v_ctx = torch.stack(v_pools, dim=1).mean(dim=1, keepdim=True)  # [B, 1, d_model]
            q_ctx = self.blind_ln_q(v_ctx)
            kv_w = self.blind_ln_kv(w_tokens)
            blind_out, _ = self.blind_xattn(q_ctx, kv_w, kv_w, need_weights=False)
            w_guided = blind_out.squeeze(1)  # [B, d_model]

        return w_pool, w_guided, v_pools, r_list


class FusionNetRoleSeparated(_BaseLightFusionNet):
    """M03/O_4 role-separated lightweight fusion head with zero-init bounded WiFi residual gate."""

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        super().__init__(
            wifi_config=wifi_config,
            video_config=video_config,
            fusion_config=fusion_config,
        )

        self.vis_res_proj = nn.ModuleList(
            [nn.Linear(self.d_model, self.d_model) for _ in range(self.fusion_video_scheme)]
        )
        self.gate_scale = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(self.fusion_video_scheme)]
        )
        self.vis_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d_model, self.head_hidden),
                    nn.ReLU(),
                    nn.Linear(self.head_hidden, 1),
                )
                for _ in range(self.fusion_video_scheme)
            ]
        )
        self.blind_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * self.d_model, self.head_hidden),
                    nn.ReLU(),
                    nn.Linear(self.head_hidden, 1),
                )
                for _ in range(len(self.unseen_indices))
            ]
        )

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wifi_data, video_data = x
        w_pool, w_guided, v_pools, r_list = self._extract_shared_features(wifi_data, video_data)

        zone_outputs: List[Optional[torch.Tensor]] = [None] * self.output_size

        for i, zone_idx in enumerate(self.seen_indices):
            h_vis = v_pools[i] + self.gate_scale[i] * torch.tanh(self.vis_res_proj[i](r_list[i]))
            zone_outputs[zone_idx] = self.vis_heads[i](h_vis)

        if len(self.unseen_indices) > 0:
            assert w_guided is not None
            h_blind = torch.cat([w_pool, w_guided], dim=-1)  # [B, 2 * d_model]
            for k, zone_idx in enumerate(self.unseen_indices):
                zone_outputs[zone_idx] = self.blind_heads[k](h_blind)

        return torch.cat(zone_outputs, dim=1).contiguous()  # type: ignore[arg-type]


class FusionNetSharedLightControl(_BaseLightFusionNet):
    """Equal-parameter single-variable shared MLP control without role separation or gate."""

    def __init__(
        self,
        wifi_config: Dict[str, Any],
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        super().__init__(
            wifi_config=wifi_config,
            video_config=video_config,
            fusion_config=fusion_config,
        )

        has_unseen = len(self.unseen_indices) > 0
        self.shared_in_dim = (2 if has_unseen else 1) * self.d_model + 2 * self.fusion_video_scheme * self.d_model

        raw_shared_hidden: Optional[Union[int, str]] = fusion_config.get("shared_hidden", "auto")
        if raw_shared_hidden is None or (
            isinstance(raw_shared_hidden, str) and raw_shared_hidden.lower() == "auto"
        ):
            target_head_params = compute_role_separated_head_params(
                d_model=self.d_model,
                head_hidden=self.head_hidden,
                num_seen=self.fusion_video_scheme,
                num_unseen=len(self.unseen_indices),
            )
            self.shared_hidden = compute_matched_shared_hidden(
                in_dim=self.shared_in_dim,
                target_head_params=target_head_params,
                output_size=self.output_size,
            )
        else:
            self.shared_hidden = int(raw_shared_hidden)
            if self.shared_hidden < 2:
                raise ValueError(f"shared_hidden must be >= 2, got {self.shared_hidden}")

        h2 = self.shared_hidden // 2
        self.shared_mlp = nn.Sequential(
            nn.Linear(self.shared_in_dim, self.shared_hidden),
            nn.ReLU(),
            nn.Linear(self.shared_hidden, h2),
            nn.ReLU(),
            nn.Linear(h2, self.output_size),
        )

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wifi_data, video_data = x
        w_pool, w_guided, v_pools, r_list = self._extract_shared_features(wifi_data, video_data)

        parts: List[torch.Tensor] = [w_pool]
        if w_guided is not None:
            parts.append(w_guided)
        parts.extend(v_pools)
        parts.extend(r_list)
        fused = torch.cat(parts, dim=-1)
        return self.shared_mlp(fused).contiguous()


__all__ = [
    "FusionNetRoleSeparated",
    "FusionNetSharedLightControl",
    "compute_matched_shared_hidden",
    "compute_role_separated_head_params",
]
