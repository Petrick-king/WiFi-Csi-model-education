"""Band-aware models: one 2D-CNN per WiFi band.

Rationale: the error analysis shows a large gap between 5 GHz (≈0.65) and
2.4 GHz (≈0.34).  A single model shares capacity across two very different
channels; the NIC knows which band it listens to, so routing to a band-specific
model is deployable.  Both the clip-level protocol (comparable with the
baseline matrix) and the strict session-level ``within`` protocol are
supported; the latter is the leakage-free check.

    python scripts/30_band_models.py --bands 2.4 5 --seeds 39 40 41 42 43 \
        --split within_clip --split-seed 39 --out results_band
    python scripts/30_band_models.py --bands 2.4 5 --seeds 39 40 41 42 43 \
        --split within --split-seed 39 --out results_band_within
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
from wimans_har.paths import CACHE_DIR  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", default=str(CACHE_DIR / "main"))
    p.add_argument("--variant", default="amp_butter")
    p.add_argument("--model", default="cnn2d")
    p.add_argument("--bands", nargs="+", default=["2.4", "5"])
    p.add_argument("--seeds", nargs="+", type=int, default=[39, 40, 41, 42, 43])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--split", default="within_clip", choices=["within", "within_clip"])
    p.add_argument("--split-seed", type=int, default=39)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "directml"],
    )
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--out", default=str(ROOT / "results_band"))
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def check_existing(run_dir: Path, args, band: str, seed: int) -> bool:
    """Return True only if an existing run matches the requested protocol.

    ``--skip-existing`` must never silently accept a run trained with another
    split mode or split seed: the directory name does not encode those fields.
    """
    path = run_dir / "result.json"
    if not path.exists():
        return False
    r = json.loads(path.read_text(encoding="utf-8"))
    expected_split_seed = args.split_seed if args.split_seed is not None else seed
    got_split = r.get("split", {})
    mismatches = []
    if r.get("variant") != args.variant:
        mismatches.append(f"variant {r.get('variant')!r}")
    if r.get("model") != args.model:
        mismatches.append(f"model {r.get('model')!r}")
    if r.get("data", {}).get("band") != band:
        mismatches.append(f"band {r.get('data', {}).get('band')!r}")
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
    jobs = [(b, s) for b in args.bands for s in args.seeds]
    print(f"[band] {len(jobs)} runs -> {args.out}")
    t0 = time.time()
    for k, (band, seed) in enumerate(jobs, 1):
        name = f"{args.variant}__{args.model}__b{band}__s{seed}"
        run_dir = Path(args.out) / name
        if args.skip_existing and check_existing(run_dir, args, band, seed):
            print(f"[{k}/{len(jobs)}] skip {name}")
            continue
        print(f"\n[{k}/{len(jobs)}] >>> {name}")
        run_training(
            cache_dir=args.cache,
            variant=args.variant,
            model_name=args.model,
            out_root=args.out,
            epochs=args.epochs,
            patience=args.patience,
            seed=seed,
            split_seed=args.split_seed,
            device=args.device,
            width=args.width,
            split=args.split,
            band=band,
            threads=args.threads,
            run_name=name,
        )
    print(f"[band] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
