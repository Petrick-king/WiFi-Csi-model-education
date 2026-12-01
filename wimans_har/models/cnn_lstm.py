"""Hybrid CNN + LSTM with a direct convolutional bypass.

The convolutional front-end compresses the CSI streams into a short feature
sequence.  An LSTM then models the order of the motion phases.  The pooled
convolutional features are concatenated with the LSTM state before the
classifier, which keeps a direct gradient path to the convolutional layers and
prevents the recurrent layer from collapsing to a constant prediction.
"""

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


class CNNLSTM(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, width: float = 1.0):
        super().__init__()
        w = lambda k: max(8, int(round(k * width)))
        hidden = w(96)
        self.norm = nn.BatchNorm1d(in_channels)
        self.features = nn.Sequential(
            _conv_block(in_channels, w(64), 9, 2),
            _conv_block(w(64), w(128), 7, 2),
            _conv_block(w(128), w(128), 5, 2),
        )
        self.lstm = nn.LSTM(
            input_size=w(128),
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2 * w(128) + 2 * hidden, w(128)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(w(128), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x.transpose(1, 2))
        h = self.features(h)  # (B, C', L)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        seq, _ = self.lstm(h.transpose(1, 2))
        last = seq[:, -1]  # forward final + backward final state
        return self.head(torch.cat([pooled, last], dim=1))
