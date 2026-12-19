from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class BasicBlock(nn.Module):
    """Hand-written ResNet BasicBlock matching original cc_fusion1 (shortcut always present)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Sequence[int] = (1, 1),
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride[0],
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=stride[1],
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        # Original code checks `if stride != 1 or in_channels != out_channels:` where `stride`
        # is a list, so the condition is always True. Keep shortcut unconditional for 308-key parity.
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride[0], bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer(x)
        out = out + self.shortcut(x)
        return F.relu(out)


class DetectionResNet34(nn.Module):
    """Hand-written ResNet34 with tse5 aligned 1-to-1 with original cc_fusion1 video backbone."""

    def __init__(self, output_size: int = 1, use_attention: bool = True) -> None:
        super().__init__()
        self.output_size = output_size
        self.use_attention = use_attention
        self.in_channels = 64

        # No ReLU in conv1, matching original cc_fusion1 ResNet34.
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.conv2 = self._make_layer(BasicBlock, 64, [[1, 1], [1, 1], [1, 1]])
        self.conv3 = self._make_layer(BasicBlock, 128, [[2, 1], [1, 1], [1, 1], [1, 1]])
        self.conv4 = self._make_layer(
            BasicBlock, 256, [[2, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]]
        )
        self.conv5 = self._make_layer(BasicBlock, 512, [[2, 1], [1, 1], [1, 1]])

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, self.output_size)

        if self.use_attention:
            self.tse5 = nn.TransformerEncoderLayer(
                512, 16, dim_feedforward=2048, batch_first=True
            )

    def _make_layer(
        self,
        block: type[BasicBlock],
        out_channels: int,
        strides: Sequence[Sequence[int]],
    ) -> nn.Sequential:
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [B, 15, 512] video token features (for 80x160 inputs)."""
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = out.flatten(2).transpose(1, 2)  # [B, 15, 512]
        if self.use_attention:
            out = self.tse5(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.extract_features(x)
        out = self.avgpool(out.transpose(1, 2))
        out = out.flatten(1)
        return self.fc(out)
