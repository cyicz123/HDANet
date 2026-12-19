import torch
import torch.nn.functional as F
from torch import nn


class DetectionLeNet(nn.Module):
    """Flat LeNet with self-attention aligned 1-to-1 with original cc_fusion1 WiFi backbone."""

    def __init__(self, output_size: int = 5, use_attention: bool = True) -> None:
        super().__init__()
        self.output_size = output_size
        self.use_attention = use_attention

        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.relu = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5, padding=2)
        self.maxpool2 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(16 * 35 * 20, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, self.output_size)

        if self.use_attention:
            self.tse = nn.TransformerEncoderLayer(
                20 * 35, 5, dim_feedforward=512, batch_first=True
            )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [B, 16, 700] WiFi token features (no ReLU after conv2, matching original)."""
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = x.flatten(2)  # [B, 16, 700]
        if self.use_attention:
            x = self.tse(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.extract_features(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
