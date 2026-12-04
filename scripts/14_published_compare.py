"""Compare our results with the published WiMANS benchmark and explain why the
numbers are not directly comparable.

    python scripts/14_published_compare.py

Reads ``results/summary.csv`` (our matrix) and optionally
``results_protocol/*/result.json`` (50 vs 100 Hz sensitivity), writes
``results/COMPARISON.md`` and ``results/figures/comparison_published.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wimans_har.rigor.report import md_table, write_md  # noqa: E402

# --- numbers from the WiMANS paper (Table 2 and Table 3), accuracy in % ----
PAPER_WIFI_ACTIVITY = {
    "2.4 GHz": {
        "CNN-1D": [59.6, 58.5, 58.0],
        "CNN-2D": [59.5, 59.0, 58.2],
        "CLSTM": [61.8, 60.9, 61.0],
        "THAT": [61.0, 60.1, 59.7],
    },
    "5 GHz": {
        "CNN-1D": [60.6, 59.0, 60.2],
        "CNN-2D": [59.8, 58.6, 59.6],
        "CLSTM": [64.2, 62.1, 64.8],
        "THAT": [61.8, 61.2, 62.1],
    },
    "dual band": {
        "CNN-1D": [60.7, 59.5, 59.7],
        "CNN-2D": [59.2, 58.5, 58.3],
        "CLSTM": [64.0, 62.4, 63.5],
        "THAT": [61.8, 61.2, 62.0],
    },
}
PAPER_VIDEO_ACTIVITY = {
    "ResNet": [72.3, 73.6, 76.5],
    "S3D": [94.0, 98.0, 98.5],
    "MViT-v1": [93.7, 90.7, 94.0],
    "MViT-v2": [95.1, 92.3, 95.2],
    "Swin-T": [96.6, 89.1, 94.1],
    "Swin-S": [95.8, 90.5, 96.1],
}
PROTOCOL_ROWS = [
    ("Задача", "multi-user, до 6 слотов, multi-label", "single-user, 9 классов, single-label"),
    ("Метрика", "accuracy по каждому слоту, %", "macro-F1 (и accuracy)"),
    ("Число людей", "0–5", "1"),
    ("Вход", "амплитуда, 3000×270, 1000 Гц", "амплитуда/фаза, 150×270/540, 50 Гц"),
    ("Разбиение", "случайное 80/20 внутри комнаты", "within_clip 70/15/15; отдельно строгий within по сессиям"),
    ("Модели", "ST-RF, MLP, LSTM, CNN-1D/2D, CLSTM, ABLSTM, THAT", "1D-CNN, 2D-CNN, CNN+LSTM, TCN; band-aware 2D-CNN"),
    ("Параметров", "0.9–5.4 млн", "0.066–0.71 млн"),
    ("Эпох", "200", "30 (base), 40 (band-aware)"),
    ("Железо", "NVIDIA RTX A5000", "CPU"),
    ("Повторов", "10 seed'ов", "5 seed'ов (butter), 3 (phase)"),
]


def load_ours():
    summary = ROOT / "results" / "summary.csv"
    if summary.exists():
        return pd.read_csv(summary)
    rows = []
    for p in (ROOT / "results").glob("*/result.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows.append(
            {
                "run": r["run"],
                "variant": r["variant"],
                "model": r["model"],
                "macro_f1": r["test"]["macro_f1"],
                "accuracy": r["test"]["accuracy"],
            }
        )
    return pd.DataFrame(rows)


def protocol_sensitivity():
    """50 Hz vs 100 Hz runs, if the extra experiment has been executed."""
    rows = []
    for p in sorted((ROOT / "results_protocol").glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        rows.append(
            {
                "fs": r["data"]["fs"],
                "run": r["run"],
                "macro_f1": r["test"]["macro_f1"],
                "accuracy": r["test"]["accuracy"],
            }
        )
    return pd.DataFrame(rows)


def main():
    args = argparse.ArgumentParser(description=__doc__).parse_args()
    ours = load_ours()
    best = ours.loc[ours["macro_f1"].idxmax()]

    lines = ["# Сравнение с опубликованным бенчмарком WiMANS", ""]
    lines.append(
        f"Наш лучший результат: **{best['variant']} + {best['model']}** — "
        f"macro-F1 = **{best['macro_f1']:.4f}**, accuracy = "
        f"**{best['accuracy']:.4f}** (single-user, 9 классов, 50 Гц)."
    )
    lines.append("")
    lines.append(
        "> Это лучший **single-seed** запуск. Многосидовый эксперимент даёт "
        "для `amp_butter` + 2D-CNN **0.4630 ± 0.0231** (5 seed'ов), для "
        "`amp_phase` + 2D-CNN **0.4707 ± 0.0363** (3 seed'а). Для сравнения "
        "с paper-протоколом используйте средние, а не лучший запуск."
    )
    lines.append("")
    lines.append(
        "> **Band-aware.** 5 ГГц, одна модель: **0.7471 ± 0.0143** без TTA, "
        "**0.7533 ± 0.0135** с TTA (clip split); строгий within (10 seed'ов) — "
        "0.7579 / **0.7734 ± 0.0203**. Ансамбль + TTA — "
        "0.7742 / **0.7913**. Dual-band: 0.5320 / 0.5275 (clip), 0.5644 / 0.5774 "
        "(within, 10 seed'ов); fixed-split baseline clip 0.4632 ± 0.0195, within "
        "0.5029 ± 0.0178. Честные приросты: +6.4…+7.5 п.п. (single) и "
        "+9.3…+12.3 п.п. (ensemble vs baseline ensemble: 0.4504 clip, 0.4791 "
        "within); парный Wilcoxon p=0.002. Это другой режим входа, а не "
        "+29 п.п. к mixed-band baseline; сравнение с baseline корректно только "
        "на одном split (`results_fixed_*`)."
    )
    lines.append("")
    lines.append("## Почему числа нельзя сравнивать напрямую")
    lines.append("")
    proto = pd.DataFrame(PROTOCOL_ROWS, columns=["аспект", "WiMANS (статья)", "наша работа"])
    lines.append(md_table(proto.set_index("аспект")))
    lines.append("")
    lines.append("## Опубликованные значения (для контекста)")
    lines.append("")
    wifi_rows = []
    for band, models in PAPER_WIFI_ACTIVITY.items():
        for model, vals in models.items():
            wifi_rows.append(
                {
                    "полоса": band,
                    "модель": model,
                    "activity accuracy, %": f"{min(vals):.1f}–{max(vals):.1f}",
                }
            )
    lines.append(md_table(pd.DataFrame(wifi_rows).set_index("полоса")))
    lines.append("")
    video_rows = [
        {"модель": m, "activity accuracy, %": f"{min(v):.1f}–{max(v):.1f}"}
        for m, v in PAPER_VIDEO_ACTIVITY.items()
    ]
    lines.append(md_table(pd.DataFrame(video_rows).set_index("модель")))
    lines.append("")
    lines.append(
        "В статье это **доля правильно предсказанных меток активности для "
        "каждого пользователя** в multi-user сценарии (0–5 человек), а не "
        "macro-F1 9-классовой single-label задачи. Поэтому 60 % статьи и "
        "49.5 % нашей работы — разные величины."
    )
    lines.append("")

    sens = protocol_sensitivity()
    if not sens.empty:
        lines.append("## Чувствительность к частоте дискретизации")
        lines.append("")
        lines.append(
            "Один и тот же пайплайн (`amp_butter` + 2D-CNN), но 100 Гц вместо "
            "50 Гц. Это количественно оценивает одну из причин различия с "
            "paper-протоколом (1000 Гц)."
        )
        lines.append("")
        lines.append(md_table(sens.set_index("fs")))
        lines.append("")
    else:
        lines.append("## Частота дискретизации")
        lines.append("")
        lines.append(
            "Мы используем 50 Гц вместо 1000 Гц и полосу 0.5–20 Гц вместо "
            "полного спектра. Это осознанное упрощение: оно в 20 раз уменьшает "
            "объём данных и стоимость обучения, но отбрасывает часть "
            "микродоплеровских компонент. Отдельный замер 50 vs 100 Гц в эту "
            "итерацию не входил и вынесен в ограничения."
        )
        lines.append("")

    lines.append("## Вывод")
    lines.append("")
    lines.append(
        "Наш результат нельзя называть «хуже статьи»: мы решаем другую, более "
        "тонкую задачу (9 классов, один человек, macro-F1) меньшими моделями "
        "на CPU. Корректное сравнение — только внутри нашей матрицы, а также "
        "с cross-environment экспериментом, где видно влияние смены комнаты."
    )
    lines.append("")
    lines.append(
        "**Почему baseline не воспроизведён буквально.** Официальный протокол — "
        "вход 3000×270 при 1000 Гц, 200 эпох, 10 seed'ов, GPU, multi-label "
        "метрика на 6 слотов. На CPU это заняло бы сотни часов и всё равно не "
        "дало бы сопоставимую метрику. Поэтому мы воспроизвели не числа, а "
        "**условия сравнения**: одинаковый сплит, эпохи и модели для всех "
        "вариантов предобработки."
    )
    write_md(ROOT / "results" / "COMPARISON.md", lines)

    # --- context chart ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(
        ["our best\n(9-class macro-F1)"],
        [best["macro_f1"] * 100],
        color="#1f77b4",
        width=0.5,
    )
    ax.axhspan(
        min(min(m) for m in PAPER_WIFI_ACTIVITY["5 GHz"].values()),
        max(max(m) for m in PAPER_WIFI_ACTIVITY["5 GHz"].values()),
        color="tab:orange",
        alpha=0.15,
        label="paper WiFi activity, 5 GHz",
    )
    ax.axhspan(
        min(min(v) for v in PAPER_VIDEO_ACTIVITY.values()),
        max(max(v) for v in PAPER_VIDEO_ACTIVITY.values()),
        color="tab:green",
        alpha=0.10,
        label="paper video activity",
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy / macro-F1, %")
    ax.set_title("Context only: different protocols, not a head-to-head comparison")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "comparison_published.png", dpi=170)
    plt.close(fig)

    print(f"[compare] saved {ROOT / 'results' / 'COMPARISON.md'}")


if __name__ == "__main__":
    main()
