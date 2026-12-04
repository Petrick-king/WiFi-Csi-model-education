"""Unit checks for the open-set scores (no model training)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_script():
    path = ROOT / "scripts" / "21_openset.py"
    spec = importlib.util.spec_from_file_location("openset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mahalanobis_flags_shifted_features():
    mod = load_script()
    rng = np.random.default_rng(0)
    known = np.vstack(
        [rng.normal(0.0, 0.1, size=(50, 4)), rng.normal(2.0, 0.1, size=(50, 4))]
    )
    y = np.array([0] * 50 + [1] * 50)
    means, inv = mod.fit_mahalanobis(known, y, 2)
    in_dist = mod.mahalanobis_score(known, means, inv)
    shifted = mod.mahalanobis_score(known + 5.0, means, inv)
    assert shifted.mean() > in_dist.mean()
