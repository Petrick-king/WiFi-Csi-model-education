"""2D-CNN over the CSI time-frequency image (input: time x channel)."""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(c_in: int, c_out: int, kernel: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            c_in,
            c_out,
            kernel_size=kernel,
            stride=stride,
            padding=kernel // 2,
            bias=False,
        ),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class CNN2D(nn.Module):
    """2D convolutions on the (time x 270 CSI streams) matrix.

    The CSI window is interpreted as a single-channel image in which one axis
    is time and the other is the flattened antenna-link / subcarrier index.
    Local 2D kernels can then capture joint time-frequency patterns such as
    Doppler signatures of a limb movement.
    """

    def __init__(self, in_channels: int, num_classes: int, width: float = 1.0):
        super().__init__()
        w = lambda k: max(4, int(round(k * width)))
        self.features = nn.Sequential(
            _conv_block(1, w(16), 5, 2),
            _conv_block(w(16), w(32), 5, 2),
            _conv_block(w(32), w(64), 3, 2),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(4 * w(64), w(128)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(w(128), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, 1, T, C)
        h = x.unsqueeze(1)
        h = self.features(h)
        return self.head(h)
