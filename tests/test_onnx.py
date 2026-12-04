"""ONNX export/read smoke test (skipped if optional deps are absent)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wimans_har.models.registry import build_model


def test_onnx_export_roundtrip(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    model = build_model("cnn2d", in_channels=4, num_classes=3)
    model.eval()
    x = torch.randn(2, 20, 4)
    path = tmp_path / "model.onnx"
    torch.onnx.export(
        model,
        x,
        path,
        input_names=["csi"],
        output_names=["logits"],
        opset_version=17,
    )
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    out = session.run(None, {"csi": x.numpy()})[0]
    assert out.shape == (2, 3)
    assert np.isfinite(out).all()
