"""Streaming inference demo: sliding 3-s window over a synthetic CSI stream.

The dataset stores independent 3-s clips, so we concatenate one test clip per
class into a 36-s stream and run the model with a 0.5-s hop.  This demonstrates
the deployment loop (window -> class every 0.5 s) and shows where boundaries
between clips create artefacts.

    python scripts/24_streaming_demo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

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

ORDER = [
    "nothing",
    "walk",
    "rotation",
    "jump",
    "wave",
    "lie_down",
    "pick_up",
    "sit_down",
    "stand_up",
    "nothing",
    "walk",
    "jump",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        default=str(ROOT / "results" / "amp_butter__cnn2d__within_clip__s39"),
    )
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--out", default=str(ROOT / "results_streaming"))
    p.add_argument("--hop", type=int, default=25, help="hop in samples (25 = 0.5 s)")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    configure_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run)
    result, ckpt = load_run(run_dir)
    model = model_from_ckpt(ckpt)
    mean, std = load_norm(run_dir)
    meta = load_meta_for_run(args.cache)
    class_names = meta["class_names"]
    labels = np.asarray(meta["labels"])
    splits = load_splits(run_dir)
    test_idx = np.asarray(splits["test"], dtype=np.int64)

    # one test clip per class, in the requested order
    chosen = []
    for name in ORDER:
        cls = class_names.index(name)
        pool = [i for i in test_idx if labels[i] == cls]
        chosen.append(int(pool[0]) if pool else int(test_idx[0]))

    ds = make_dataset(args.cache, result["variant"], chosen, meta, mean, std)
    pieces, true_segments = [], []
    for k in range(len(ds)):
        x, _ = ds[k]
        pieces.append(x.numpy())
        true_segments.append(labels[chosen[k]])
    stream = np.concatenate(pieces, axis=0)  # (N, C)
    win = pieces[0].shape[0]
    T = stream.shape[0]
    starts = list(range(0, T - win + 1, args.hop))

    rows = []
    model.eval()
    with torch.no_grad():
        for s in starts:
            x = torch.from_numpy(stream[s : s + win][None, ...])
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[0].numpy()
            pred = int(prob.argmax())
            center = s + win // 2
            true = int(true_segments[min(center // win, len(true_segments) - 1)])
            boundary = (s // win) != ((s + win - 1) // win)
            rows.append(
                {
                    "time_s": center / 50.0,
                    "true": class_names[true],
                    "pred": class_names[pred],
                    "confidence": float(prob[pred]),
                    "boundary": boundary,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "streaming_predictions.csv", index=False)
    acc = float((df["true"] == df["pred"]).mean())
    steady = df[~df["boundary"]]
    steady_acc = float((steady["true"] == steady["pred"]).mean()) if len(steady) else float("nan")

    lines = ["# Streaming-инференс: скользящее окно", ""]
    lines.append(
        f"Модель: `{result['run']}`. Поток собран из {len(chosen)} тестовых "
        f"клипов (по одному на класс), длина {T/50:.1f} с, окно 3 с, шаг "
        f"{args.hop/50:.1f} с. Это **демонстрация цикла инференса**, а не "
        "непрерывная запись: на стыках клипов возможны артефакты."
    )
    lines.append("")
    lines.append(f"Точность по окнам: **{acc:.4f}** ({len(df)} предсказаний).")
    lines.append("")
    lines.append(
        f"Только «устойчивые» окна, не задевающие стык клипов: "
        f"**{steady_acc:.4f}** ({len(steady)} из {len(df)}). Разница — цена "
        "искусственных границ; в реальном непрерывном потоке их нет."
    )
    lines.append("")
    lines.append("## Первые 20 предсказаний")
    lines.append("")
    lines.append(md_table(df.head(20).set_index("time_s")))
    write_md(out / "STREAMING.md", lines)

    # --- plot -------------------------------------------------------------
    cls_to_i = {c: i for i, c in enumerate(class_names)}
    y_true = [cls_to_i[c] for c in df["true"]]
    y_pred = [cls_to_i[c] for c in df["pred"]]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.step(df["time_s"], y_true, where="mid", color="black", lw=1.6, label="true")
    ax.plot(
        df["time_s"], y_pred, "o", ms=4, alpha=0.8, color="tab:red", label="predicted"
    )
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("time, s")
    ax.set_ylabel("activity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Sliding-window inference over a concatenated CSI stream")
    fig.tight_layout()
    fig.savefig(out / "streaming_timeline.png", dpi=170)
    plt.close(fig)
    print(f"[streaming] {len(df)} windows, accuracy {acc:.4f} -> {out}")


if __name__ == "__main__":
    main()
