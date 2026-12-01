"""Build the preprocessed feature cache from the raw WiMANS .mat captures.

Example
-------
    python scripts/01_build_cache.py --out cache/main --fs 50 --workers 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wimans_har.cache import build_cache, cache_summary  # noqa: E402
from wimans_har.paths import CACHE_DIR, DEFAULT_VARIANTS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(CACHE_DIR / "main"))
    p.add_argument("--task", default="single", choices=["single", "multi"])
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    p.add_argument("--fs", type=float, default=50.0, help="target sampling rate, Hz")
    p.add_argument("--duration", type=float, default=3.0)
    p.add_argument("--native-fs", type=float, default=1000.0)
    p.add_argument("--band-low", type=float, default=0.5)
    p.add_argument("--band-high", type=float, default=20.0)
    p.add_argument("--butter-order", type=int, default=4)
    p.add_argument("--wavelet", default="db4")
    p.add_argument("--wavelet-level", type=int, default=4)
    p.add_argument("--bands", nargs="+", default=["2.4", "5"])
    p.add_argument(
        "--environments",
        nargs="+",
        default=["classroom", "meeting_room", "empty_room"],
    )
    p.add_argument("--users", nargs="+", default=["1"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = build_cache(
        args.out,
        task=args.task,
        variants=args.variants,
        fs=args.fs,
        duration=args.duration,
        native_fs=args.native_fs,
        band_low=args.band_low,
        band_high=args.band_high,
        butter_order=args.butter_order,
        wavelet=args.wavelet,
        wavelet_level=args.wavelet_level,
        bands=tuple(args.bands),
        environments=tuple(args.environments),
        users=tuple(args.users),
        limit=args.limit,
        workers=args.workers,
        force=args.force,
    )
    print()
    print(cache_summary(out).to_string(index=False))


if __name__ == "__main__":
    main()
