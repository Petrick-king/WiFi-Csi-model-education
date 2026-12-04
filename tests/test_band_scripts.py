"""The ``--skip-existing`` guard must validate the protocol, not just paths."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_result(run_dir: Path, *, split_seed: int = 39) -> None:
    run_dir.mkdir(parents=True)
    payload = {
        "run": run_dir.name,
        "model": "cnn2d",
        "variant": "amp_butter",
        "seed": 39,
        "split": {"mode": "within", "seed": split_seed},
        "data": {"band": "5"},
    }
    (run_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def test_band_skip_guard_accepts_matching_run(tmp_path):
    mod = load_script("30_band_models.py")
    run_dir = tmp_path / "amp_butter__cnn2d__b5__s39"
    write_result(run_dir)
    args = SimpleNamespace(
        variant="amp_butter", model="cnn2d", split="within", split_seed=39
    )
    assert mod.check_existing(run_dir, args, "5", 39) is True


def test_band_skip_guard_rejects_other_split_seed(tmp_path):
    mod = load_script("30_band_models.py")
    run_dir = tmp_path / "amp_butter__cnn2d__b5__s39"
    write_result(run_dir, split_seed=40)
    args = SimpleNamespace(
        variant="amp_butter", model="cnn2d", split="within", split_seed=39
    )
    with pytest.raises(SystemExit, match="split_seed"):
        mod.check_existing(run_dir, args, "5", 39)


def test_multiseed_skip_guard_rejects_other_split_mode(tmp_path):
    mod = load_script("10_multiseed.py")
    run_dir = tmp_path / "amp_butter__cnn2d__within__s39"
    write_result(run_dir)
    args = SimpleNamespace(
        variant="amp_butter", model="cnn2d", split="within_clip", split_seed=39
    )
    with pytest.raises(SystemExit, match="split"):
        mod.check_existing(run_dir, args, "amp_butter", "cnn2d", 39)


def test_train_run_name_encodes_split_seed():
    mod = load_script("02_train.py")
    name = mod.run_name("amp_butter", "cnn2d", "within", 40, "5", 39)
    assert name == "amp_butter__cnn2d__within__s40__b5__sp39"
    assert mod.run_name("v", "cnn2d", "within", 39, None, 39).endswith("__s39")


def test_band_ensemble_averages_aligned_probabilities():
    mod = load_script("31_band_eval.py")
    idx = np.array([10, 11, 12])
    probs = np.array(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]], dtype=np.float32
    )
    out = mod.ensemble_probs([(idx, probs), (idx, probs)], [10, 11, 12])
    assert np.allclose(out, probs)
    y = np.array([0, 1, 2])
    lo, hi = mod.bootstrap_ci(y, y, n=50)
    assert lo <= hi
