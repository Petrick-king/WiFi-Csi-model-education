"""Model factory."""

from __future__ import annotations

import torch
from torch import nn

from .cnn1d import CNN1D
from .cnn2d import CNN2D
from .cnn_lstm import CNNLSTM
from .tcn import TCN

_REGISTRY = {
    "cnn1d": CNN1D,
    "cnn2d": CNN2D,
    "cnn_lstm": CNNLSTM,
    "tcn": TCN,
}


def build_model(
    name: str,
    in_channels: int,
    num_classes: int,
    width: float = 1.0,
) -> nn.Module:
    if name not in _REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(_REGISTRY)}")
    return _REGISTRY[name](
        in_channels=in_channels, num_classes=num_classes, width=width
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["build_model", "count_parameters"]
