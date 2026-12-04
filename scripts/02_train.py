"""Train one or several (preprocessing variant x architecture) models.

Examples
--------
    # one run
    python scripts/02_train.py --variant amp_phase --model cnn1d

    # the full comparison matrix
    python scripts/02_train.py --variants amp_raw amp_butter amp_wavelet amp_phase \
        --models cnn1d cnn2d cnn_lstm tcn --epochs 30

    # quick smoke test
    python scripts/02_train.py --variant amp_raw --model cnn1d --epochs 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wimans_har.engine import run_training  # noqa: E402
from wimans_har.paths import CACHE_DIR, MODELS, RESULTS_DIR, VARIANTS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=str(CACHE_DIR / "main"))
    p.add_argument("--variants", nargs="+", default=["amp_raw"])
    p.add_argument("--models", nargs="+", default=["cnn1d"])
    p.add_argument("--out", default=str(RESULTS_DIR))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "directml"],
        help="training device; auto = CUDA -> DirectML -> CPU",
    )
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument(
        "--split",
        default="within",
        choices=["within", "within_clip", "cross_env", "cross_band"],
    )
    p.add_argument("--test-env", default="classroom")
    p.add_argument("--test-band", default="5")
    p.add_argument("--band", default=None, choices=["2.4", "5"])
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--per-sample-norm", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_name(
    variant: str,
    model: str,
    split: str,
    seed: int,
    band: str | None = None,
    split_seed: int | None = None,
) -> str:
    suffix = f"__b{band}" if band else ""
    name = f"{variant}__{model}__{split}__s{seed}{suffix}"
    if split_seed is not None and split_seed != seed:
        name += f"__sp{split_seed}"
    return name


def main():
    args = parse_args()
    for v in args.variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {list(VARIANTS)}")
    for m in args.models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}; choose from {MODELS}")

    jobs = [(v, m) for v in args.variants for m in args.models]
    print(f"[train] {len(jobs)} run(s): {jobs}")
    if args.dry_run:
        return

    t_all = time.time()
    for k, (variant, model) in enumerate(jobs, 1):
        name = run_name(
            variant, model, args.split, args.seed, args.band, args.split_seed
        )
        run_dir = Path(args.out) / name
        if args.skip_existing and (run_dir / "result.json").exists():
            print(f"[{k}/{len(jobs)}] skip existing {name}")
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
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            seed=args.seed,
            split_seed=args.split_seed,
            device=args.device,
            width=args.width,
            split=args.split,
            test_env=args.test_env,
            test_band=args.test_band,
            augment=not args.no_augment,
            per_sample_norm=args.per_sample_norm,
            band=args.band,
            grad_clip=args.grad_clip,
            threads=args.threads,
            num_workers=args.num_workers,
            bench=not args.no_bench,
            run_name=name,
        )
    print(f"\n[train] all runs finished in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
