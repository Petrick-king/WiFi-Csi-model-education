"""Re-measure inference cost of already trained models.

The latency of the same network depends strongly on the CPU thread budget.
Running this script with ``--threads 1`` gives a realistic estimate for a
low-power edge device, while ``--threads 8`` reflects a laptop.

    python scripts/03_benchmark.py --results results --threads 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from wimans_har.bench import benchmark_model  # noqa: E402
from wimans_har.models.registry import build_model  # noqa: E402
from wimans_har.paths import RESULTS_DIR  # noqa: E402
from wimans_har.utils import configure_threads, save_json  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(RESULTS_DIR))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    p.add_argument("--iters", type=int, default=30)
    return p.parse_args()


def main():
    args = parse_args()
    threads = configure_threads(args.threads)
    print(f"[bench] threads={threads}")
    rows = []
    for ckpt_path in sorted(Path(args.results).glob("*/model.pt")):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(
            ckpt["model"],
            in_channels=ckpt["channels"],
            num_classes=ckpt["num_classes"],
            width=ckpt.get("width", 1.0),
        )
        model.load_state_dict(ckpt["state_dict"])
        res = benchmark_model(
            model,
            (ckpt["seq_len"], ckpt["channels"]),
            num_classes=ckpt["num_classes"],
            task=ckpt.get("task", "single"),
            batch_sizes=tuple(args.batch_sizes),
            iters=args.iters,
        )
        res["threads"] = threads
        save_json(res, ckpt_path.parent / f"bench_t{threads}.json")
        rows.append(
            (
                ckpt_path.parent.name,
                res["parameters"],
                res["gflops_per_sample"],
                res["batch_1"]["latency_mean_ms"],
                res[f"batch_{max(args.batch_sizes)}"]["latency_mean_ms"],
                res[f"throughput_{max(args.batch_sizes)}_samples_per_s"],
            )
        )
        print(
            f"{ckpt_path.parent.name:45s} params={res['parameters']:>9,} "
            f"GFLOPs={res['gflops_per_sample']:>6} "
            f"lat1={res['batch_1']['latency_mean_ms']:>7.2f} ms"
        )

    if not rows:
        print("[bench] no model.pt found")
        return
    try:
        import pandas as pd

        df = pd.DataFrame(
            rows,
            columns=[
                "run",
                "parameters",
                "gflops_per_sample",
                "latency_ms_b1",
                "latency_ms_bmax",
                "throughput_sps",
            ],
        )
        out = Path(args.results) / f"benchmark_t{threads}.csv"
        df.to_csv(out, index=False)
        print(f"[bench] saved {out}")
    except Exception as exc:  # pragma: no cover
        print(f"[bench] could not save csv: {exc}")


if __name__ == "__main__":
    main()
