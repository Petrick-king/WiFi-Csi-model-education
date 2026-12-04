"""Evaluate a seed ensemble of mixed-band baseline runs.

The band-aware paper compares a *seed ensemble* with a *single-seed mean* from
the baseline.  That is not apples-to-apples.  This script computes the missing
baseline ensemble on the same fixed split, with and without TTA, and writes
``ENSEMBLE.md`` next to the runs.

    python scripts/16_ensemble.py --results results_fixed_clip
    python scripts/16_ensemble.py --results results_fixed_within
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
)
from wimans_har.rigor.report import md_table, write_md  # noqa: E402
from wimans_har.utils import configure_threads  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(ROOT / "results_fixed_clip"))
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--tta-shifts", nargs="+", type=int, default=[-10, -5, 0, 5, 10])
    return p.parse_args()


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def bootstrap_ci(y, pred, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def predict_probs(model, ds, shifts):
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=128, shuffle=False)
    all_probs, ys = [], []
    shifts = shifts or [0]
    with torch.no_grad():
        for x, y in loader:
            batch = [
                torch.softmax(model(torch.roll(x, sh, dims=1)), dim=1)
                for sh in shifts
            ]
            all_probs.append(torch.stack(batch).mean(0).numpy())
            ys.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(ys)


def main():
    args = parse_args()
    configure_threads(args.threads)
    results = Path(args.results)
    runs = sorted(results.glob("*/result.json"))
    if not runs:
        raise SystemExit(f"no runs in {results}")

    meta = load_meta_for_run(args.cache)
    labels = np.asarray(meta["labels"])
    rows = []
    ensemble: dict[str, dict[int, np.ndarray]] = {"plain": {}, "tta": {}}
    y_ref = None
    protocol = None
    for path in runs:
        result = json.loads(path.read_text(encoding="utf-8"))
        run_dir = path.parent
        split = result["split"]
        key = (split["mode"], int(split["seed"]), result["variant"], result["model"])
        protocol = protocol or key
        if key != protocol:
            raise SystemExit(
                f"runs mix protocols/variants: {protocol} vs {key} ({run_dir.name})"
            )
        ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
        model = model_from_ckpt(ckpt)
        mean, std = load_norm(run_dir)
        idx = np.asarray(load_splits(run_dir)["test"], dtype=np.int64)
        ds = make_dataset(args.cache, result["variant"], idx, meta, mean, std)
        row = {"seed": int(result["seed"]), "single_f1": result["test"]["macro_f1"]}
        for mode, shifts in (("plain", [0]), ("tta", args.tta_shifts)):
            probs, y = predict_probs(model, ds, shifts)
            if y_ref is None:
                y_ref = y
            elif not np.array_equal(y_ref, y):
                raise SystemExit(f"test order differs in {run_dir.name}")
            row[f"{mode}_f1"] = metrics(y, probs.argmax(1))["macro_f1"]
            for j, k in enumerate(idx):
                ensemble[mode][int(k)] = probs[j]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("seed")
    out = {"plain": {}, "tta": {}}
    for mode in ("plain", "tta"):
        order = sorted(ensemble[mode])
        y = labels[order]
        probs = np.stack([ensemble[mode][k] for k in order])
        pred = probs.argmax(1)
        out[mode] = metrics(y, pred)
        out[mode]["ci_low"], out[mode]["ci_high"] = bootstrap_ci(y, pred)
        out[mode]["n_test"] = len(order)

    lines = ["# Ансамбль baseline-моделей", ""]
    lines.append(
        f"Протокол: `{protocol[0]}` (`split_seed={protocol[1]}`), "
        f"variant=`{protocol[2]}`, model=`{protocol[3]}`, "
        f"seed'ов: {len(df)}."
    )
    lines.append("")
    lines.append("## По seed'ам")
    lines.append("")
    lines.append(md_table(df.set_index("seed")))
    lines.append("")
    lines.append("## Среднее одиночных моделей")
    lines.append("")
    mean = df[["single_f1", "plain_f1", "tta_f1"]].agg(["mean", "std"]).T
    lines.append(md_table(mean, 4))
    lines.append("")
    lines.append("## Ансамбль")
    lines.append("")
    ens = pd.DataFrame(
        [
            {
                "mode": mode,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "ci_low": m["ci_low"],
                "ci_high": m["ci_high"],
                "n_test": m["n_test"],
            }
            for mode, m in out.items()
        ]
    ).set_index("mode")
    lines.append(md_table(ens))
    lines.append("")
    lines.append(
        "Именно эти числа нужно сравнивать с band-aware ensemble: "
        "single-vs-single и ensemble-vs-ensemble."
    )
    write_md(results / "ENSEMBLE.md", lines)
    print(df.to_string(index=False))
    print(f"[ensemble] plain: {out['plain']}")
    print(f"[ensemble] TTA:   {out['tta']}")
    print(f"[ensemble] saved {results / 'ENSEMBLE.md'}")


if __name__ == "__main__":
    main()
