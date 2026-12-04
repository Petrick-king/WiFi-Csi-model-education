"""Classify one raw WiMANS ``.mat`` capture with a finished run.

Example
-------
    python scripts/32_predict.py \
        --run results_band/amp_butter__cnn2d__b5__s39 \
        --mat WiMANS/dataset/.../act_7_...mat --topk 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wimans_har.inference import predict_mat  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="run directory with model.pt")
    p.add_argument("--mat", required=True, help="raw WiMANS .mat capture")
    p.add_argument(
        "--cache",
        default=None,
        help="cache dir with meta.json (default: path recorded in result.json)",
    )
    p.add_argument("--topk", type=int, default=3)
    p.add_argument(
        "--tta",
        action="store_true",
        help="average softmax over time shifts -10..+10 samples",
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    return p.parse_args()


def main():
    args = parse_args()
    shifts = [-10, -5, 0, 5, 10] if args.tta else None
    out = predict_mat(
        args.mat,
        args.run,
        topk=args.topk,
        tta_shifts=shifts,
        cache_dir=args.cache,
    )
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    print(f"run:       {out['run']} ({out['variant']})")
    print(f"file:      {out['source']}")
    print(f"predicted: {out['class_name']} ({out['confidence']:.3f})")
    print("top-k:")
    for item in out["topk"]:
        print(
            f"  {item['class_name']:12s} "
            f"class={item['class_index']:2d} p={item['probability']:.3f}"
        )


if __name__ == "__main__":
    main()
