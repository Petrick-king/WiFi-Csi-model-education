"""1D-CNN over the CSI time series (input: time x channel)."""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(c_in: int, c_out: int, kernel: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(
            c_in,
            c_out,
            kernel_size=kernel,
            stride=stride,
            padding=kernel // 2,
            bias=False,
        ),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class CNN1D(nn.Module):
    """Three strided 1D convolutions + global average/max pooling.

    Each CSI stream (antenna_link x subcarrier) is treated as one input
    channel of a 1D temporal signal, which matches the physical layout of the
    Intel-5300 measurements.
    """

    def __init__(self, in_channels: int, num_classes: int, width: float = 1.0):
        super().__init__()
        w = lambda k: max(8, int(round(k * width)))
        self.norm = nn.BatchNorm1d(in_channels)
        self.features = nn.Sequential(
            _conv_block(in_channels, w(64), 9, 2),
            _conv_block(w(64), w(128), 7, 2),
            _conv_block(w(128), w(128), 5, 2),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(2 * w(128), w(128)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(w(128), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        h = self.norm(x.transpose(1, 2))
        h = self.features(h)
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(h)
