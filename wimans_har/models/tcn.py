"""Temporal Convolutional Network (Bai et al., 2018) for CSI sequences.

Dilated causal convolutions give an exponentially growing receptive field with
a linear number of parameters, which makes a TCN a natural lightweight
alternative to recurrent models for 3-second CSI windows.
"""

from __future__ import annotations

import torch
from torch import nn


class _Chomp1d(nn.Module):
    """Remove the right padding that makes a convolution causal."""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp] if self.chomp > 0 else x


class _TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation, padding=pad)
        self.chomp1 = _Chomp1d(pad)
        self.norm1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation, padding=pad)
        self.chomp2 = _Chomp1d(pad)
        self.norm2 = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.down = (
            nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.chomp1(self.conv1(x)))))
        h = self.drop(self.act(self.norm2(self.chomp2(self.conv2(h)))))
        return self.act(h + self.down(x))


class TCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        width: float = 1.0,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        ch = max(16, int(round(96 * width)))
        self.norm = nn.BatchNorm1d(in_channels)
        # A strided convolutional stem (as in the 1D-CNN baseline) both mixes
        # the CSI streams and gives the network a well-conditioned first layer;
        # a bare 1x1 projection was found to collapse on this dataset.
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, ch, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                _TemporalBlock(ch, ch, kernel, d, dropout)
                for d in dilations
            ]
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(2 * ch, ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(ch, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x.transpose(1, 2))
        h = self.blocks(self.stem(h))
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(h)
