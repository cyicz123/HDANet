from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.models.components.pretrained_utils import load_video_backbones, load_wifi_backbone
from src.utils import RankedLogger


class _BaseFusionNet(nn.Module):
    """Shared backbone loading, freeze eval-lock, and feature extraction for fusion models."""

    def __init__(self) -> None:
        super().__init__()
        self.log = RankedLogger(self.__class__.__name__)
        self._freeze_wifi: bool = False
        self._freeze_video: bool = False

    def _init_fusion_backbones(
        self,
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        """Initialize shared fusion metadata and video backbones without creating legacy fcvideo_list."""
        self.fusion_video_scheme = int(fusion_config.get("fusion_video_scheme", 5))
        self.video_list = list(fusion_config.get("video_indices", [3, 5, 4, 2, 1]))
        self.output_size = int(fusion_config.get("output_size", 5))

        self._video_expected_split_protocol = video_config.get("expected_split_protocol")
        self._video_pretrained_list = list(video_config.get("pretrained_list") or [])
        self.resnet_models, self._freeze_video = load_video_backbones(
            video_config=video_config,
            fusion_video_scheme=self.fusion_video_scheme,
            video_list=self.video_list,
            log=self.log,
        )

    def _init_fusion_common(
        self,
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        """Initialize shared fusion metadata, video backbones, and per-camera projection layers."""
        self._init_fusion_backbones(video_config=video_config, fusion_config=fusion_config)
        self.fcvideo_list = nn.ModuleList(
            [nn.Linear(512, 700) for _ in range(self.fusion_video_scheme)]
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def _init_mlp_head(self, fc1_input_features: int) -> None:
        """Initialize the 3-layer regression MLP head."""
        self.fc1 = nn.Linear(fc1_input_features, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, self.output_size)

    def _apply_mlp_head(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the 3-layer regression MLP head."""
        out = F.relu(self.fc1(features))
        out = F.relu(self.fc2(out))
        return self.fc3(out).contiguous()

    def _encode_camera_video(self, camera_slot: int, video_data: torch.Tensor) -> torch.Tensor:
        """Extract projected spatial token features for one camera slot."""
        start_idx = camera_slot * 3
        end_idx = start_idx + 3
        resnet = self.resnet_models[camera_slot]

        current_video_data = video_data[:, start_idx:end_idx, :, :]
        video_feature = resnet.extract_features(current_video_data)  # [B, 15, 512]
        return self.fcvideo_list[camera_slot](video_feature)

    def _forward_per_camera_tsd(
        self, query_features: torch.Tensor, video_data: torch.Tensor
    ) -> torch.Tensor:
        """Original HDANet per-camera TransformerDecoder fusion and MLP readout."""
        fusion_fs = query_features
        for i in range(self.fusion_video_scheme):
            video_feature = self._encode_camera_video(i, video_data)
            decoded_feature = self.tsd_list[i](query_features, video_feature)
            pooled_feature = self.avgpool(video_feature.transpose(1, 2)).transpose(1, 2)
            fusion_fs = torch.cat([fusion_fs, decoded_feature, pooled_feature], dim=1)
        return self._apply_mlp_head(fusion_fs.flatten(1))

    def _collect_all_video_tokens(self, video_data: torch.Tensor) -> torch.Tensor:
        """Collect per-camera spatial + pooled tokens concatenated along sequence dim."""
        video_features_list: List[torch.Tensor] = []
        for i in range(self.fusion_video_scheme):
            video_feature = self._encode_camera_video(i, video_data)
            pooled_feature = self.avgpool(video_feature.transpose(1, 2)).transpose(1, 2)
            video_features_list.append(torch.cat([video_feature, pooled_feature], dim=1))
        return torch.cat(video_features_list, dim=1)

    def train(self, mode: bool = True) -> "_BaseFusionNet":
        """Keep frozen WiFi/Video backbones locked in eval mode across train() calls."""
        super().train(mode)
        if self._freeze_wifi and getattr(self, "lenet", None) is not None:
            self.lenet.eval()
        if self._freeze_video and getattr(self, "resnet_models", None) is not None:
            for resnet in self.resnet_models:
                resnet.eval()
        return self


class FusionNet(_BaseFusionNet):
    """多模态融合模型，严格对齐原版 HDANet 每路相机独立 fcvideo + tsd 结构。"""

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
        self._init_fusion_common(video_config=video_config, fusion_config=fusion_config)

        self.tsd_list = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=700, nhead=10, dim_feedforward=2048, batch_first=True
                )
                for _ in range(self.fusion_video_scheme)
            ]
        )
        fc1_input_features = (16 + self.fusion_video_scheme * 17) * 700
        self._init_mlp_head(fc1_input_features)

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        wifi_data, video_data = x
        wifi_f = self.lenet.extract_features(wifi_data)  # [B, 16, 700]
        return self._forward_per_camera_tsd(wifi_f, video_data)


class FusionNetDecoder(_BaseFusionNet):
    """多模态融合模型，融合WiFi和视频特征进行人数估计，采用encoder-decoder架构。"""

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
        self._init_fusion_common(video_config=video_config, fusion_config=fusion_config)

        self.tsd = nn.TransformerDecoderLayer(
            d_model=700, nhead=10, dim_feedforward=2048, batch_first=True
        )
        self._init_mlp_head(16 * 700)

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        wifi_data, video_data = x
        wifi_f = self.lenet.extract_features(wifi_data)  # [B, 16, 700]
        all_video_features = self._collect_all_video_tokens(video_data)
        decoded_features = self.tsd(wifi_f, all_video_features)
        return self._apply_mlp_head(decoded_features.flatten(1))


class FusionNetMatchedNoWiFi(FusionNet):
    """同拓扑同参数量单变量无WiFi对照模型：完全复用FusionNet拓扑，以零输入冻结WiFi骨干产出常量query。"""

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """前向传播（完全忽略传入的wifi_data，仅以同shape全零张量通过冻结WiFi骨干）。"""
        wifi_data, video_data = x
        zero_wifi = torch.zeros_like(wifi_data)
        wifi_f = self.lenet.extract_features(zero_wifi)  # [B, 16, 700] constant query
        return self._forward_per_camera_tsd(wifi_f, video_data)
