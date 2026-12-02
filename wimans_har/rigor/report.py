"""Small Markdown helpers shared by the analysis scripts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
        else:
            df[c] = df[c].astype(str)
    header = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    sep = "| " + " | ".join(["---"] * (len(df.columns) + 1)) + " |"
    body = [
        "| " + " | ".join([str(i)] + [str(v) for v in r]) + " |"
        for i, r in zip(df.index, df.values)
    ]
    return "\n".join([header, sep] + body)


def write_md(path: str | Path, lines: list[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
