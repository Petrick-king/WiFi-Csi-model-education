"""Forward-shape tests for all four architectures."""

from __future__ import annotations

import pytest
import torch

from wimans_har.models.registry import build_model, count_parameters


@pytest.mark.parametrize("name", ["cnn1d", "cnn2d", "cnn_lstm", "tcn"])
def test_model_forward_shape(name):
    model = build_model(name, in_channels=27, num_classes=9)
    x = torch.zeros(2, 40, 27)
    y = model(x)
    assert y.shape == (2, 9)
    assert count_parameters(model) > 0


@pytest.mark.parametrize("name", ["cnn1d", "cnn2d", "cnn_lstm", "tcn"])
def test_model_handles_540_channels(name):
    model = build_model(name, in_channels=540, num_classes=9)
    x = torch.zeros(1, 30, 540)
    assert model(x).shape == (1, 9)
