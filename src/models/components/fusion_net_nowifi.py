from typing import Any, Dict, Tuple

import torch
from torch import nn

from src.models.components.fusion_net import FusionNetMatchedNoWiFi, _BaseFusionNet


class FusionNetNoWiFi(_BaseFusionNet):
    """无WiFi多模态对比模型（Decoder架构）"""

    def __init__(
        self,
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.learnable_query = nn.Parameter(torch.empty(1, 16, 700))
        nn.init.xavier_uniform_(self.learnable_query)

        self._init_fusion_common(video_config=video_config, fusion_config=fusion_config)
        self.tsd = nn.TransformerDecoderLayer(
            d_model=700, nhead=10, dim_feedforward=2048, batch_first=True
        )
        self._init_mlp_head(16 * 700)

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        _, video_data = x
        batch_size = video_data.shape[0]
        query_vector = self.learnable_query.expand(batch_size, -1, -1)
        all_video_features = self._collect_all_video_tokens(video_data)
        decoded_features = self.tsd(query_vector, all_video_features)
        return self._apply_mlp_head(decoded_features.flatten(1))


class FusionNetNoWiFiEncoder(_BaseFusionNet):
    """无WiFi对比模型Encoder，使用Transformer Encoder和CLS Token的模式。"""

    def __init__(
        self,
        video_config: Dict[str, Any],
        fusion_config: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 700))
        nn.init.xavier_uniform_(self.cls_token)

        self._init_fusion_common(video_config=video_config, fusion_config=fusion_config)
        self.tse = nn.TransformerEncoderLayer(
            d_model=700, nhead=10, dim_feedforward=2048, batch_first=True
        )
        self._init_mlp_head(700)

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        _, video_data = x
        batch_size = video_data.shape[0]
        all_video_features = self._collect_all_video_tokens(video_data)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        input_seq = torch.cat((cls_tokens, all_video_features), dim=1)
        encoder_output = self.tse(input_seq)
        cls_output = encoder_output[:, 0]
        return self._apply_mlp_head(cls_output)


__all__ = ["FusionNetMatchedNoWiFi", "FusionNetNoWiFi", "FusionNetNoWiFiEncoder"]