"""Run the key configurations with several random seeds.

Every run is written to its own directory ``<variant>__<model>__<split>__s<seed>``
under ``--out`` (default ``results_seeds``), so the baseline ``results/`` is
never touched.

Use ``--split-seed`` to keep one fixed train/val/test split across model seeds
(required for a valid seed ensemble and for protocol-matched comparisons).

    python scripts/10_multiseed.py --seeds 39 40 41 42 43 --split-seed 39

Runtime on CPU: ~3-4 hours for the default 12 runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wimans_har.engine import run_training  # noqa: E402
from wimans_har.paths import CACHE_DIR, MODELS, VARIANTS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=str(CACHE_DIR / "main"))
    p.add_argument(
        "--variants",
        nargs="+",
        default=["amp_butter", "amp_phase", "amp_wavelet", "phase_only"],
    )
    p.add_argument("--models", nargs="+", default=["cnn2d"])
    p.add_argument("--seeds", nargs="+", type=int, default=[39, 40, 41])
    p.add_argument("--out", default=str(ROOT / "results_seeds"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--split", default="within_clip")
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "directml"],
    )
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def check_existing(run_dir: Path, args, variant: str, model: str, seed: int) -> bool:
    """Return True only if an existing run matches the requested protocol."""
    path = run_dir / "result.json"
    if not path.exists():
        return False
    r = json.loads(path.read_text(encoding="utf-8"))
    expected_split_seed = args.split_seed if args.split_seed is not None else seed
    got_split = r.get("split", {})
    mismatches = []
    if r.get("variant") != variant:
        mismatches.append(f"variant {r.get('variant')!r}")
    if r.get("model") != model:
        mismatches.append(f"model {r.get('model')!r}")
    if r.get("seed") != seed:
        mismatches.append(f"seed {r.get('seed')!r}")
    if got_split.get("mode") != args.split:
        mismatches.append(f"split {got_split.get('mode')!r}")
    if got_split.get("seed") != expected_split_seed:
        mismatches.append(
            f"split_seed {got_split.get('seed')!r} (expected {expected_split_seed})"
        )
    if mismatches:
        raise SystemExit(
            f"refusing to skip {run_dir.name}: existing run has "
            + ", ".join(mismatches)
            + ". Use another --out or remove the directory."
        )
    return True


def main():
    args = parse_args()
    for v in args.variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}: {list(VARIANTS)}")
    for m in args.models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}: {MODELS}")

    jobs = [
        (v, m, s)
        for v in args.variants
        for m in args.models
        for s in args.seeds
    ]
    print(f"[multiseed] {len(jobs)} runs -> {args.out}")
    for v, m, s in jobs:
        print(f"  {v:14s} {m:9s} seed={s}")
    if args.dry_run:
        return

    t0 = time.time()
    for k, (variant, model, seed) in enumerate(jobs, 1):
        name = f"{variant}__{model}__{args.split}__s{seed}"
        run_dir = Path(args.out) / name
        if args.skip_existing and check_existing(run_dir, args, variant, model, seed):
            print(f"[{k}/{len(jobs)}] skip {name}")
            continue
        print(f"\n[{k}/{len(jobs)}] >>> {name}")
        run_training(
            cache_dir=args.cache,
            variant=variant,
            model_name=model,
            out_root=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=seed,
            split_seed=args.split_seed,
            device=args.device,
            width=args.width,
            split=args.split,
            threads=args.threads,
            run_name=name,
        )
    print(f"\n[multiseed] done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
