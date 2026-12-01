"""Parsing the WiMANS ``annotation.csv`` and building the label matrix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ACTIVITIES, ACTIVITY_TO_INDEX, ANNOTATION_CSV

USER_ACTIVITY_COLS = [f"user_{i}_activity" for i in range(1, 7)]
USER_LOCATION_COLS = [f"user_{i}_location" for i in range(1, 7)]


def load_annotation(path: str | Path = ANNOTATION_CSV) -> pd.DataFrame:
    """Read the annotation table.

    All columns are kept as literal strings (``"nan"`` marks an empty user
    slot), therefore automatic NA conversion is disabled.
    """
    df = pd.read_csv(
        str(path), dtype=str, keep_default_na=False, na_filter=False
    )
    df.columns = [c.strip() for c in df.columns]
    return df


def select_samples(
    df: pd.DataFrame,
    *,
    bands: tuple[str, ...] = ("2.4", "5"),
    environments: tuple[str, ...] = ("classroom", "meeting_room", "empty_room"),
    users: tuple[str, ...] = ("1",),
    task: str = "single",
    limit: int | None = None,
) -> pd.DataFrame:
    """Filter the annotation table by band, environment and number of users.

    ``task="single"`` keeps recordings with exactly one person (9-class
    classification); ``task="multi"`` keeps 1..5 people and returns a
    multi-label target (9 activities, multi-hot).
    """
    out = df.copy()
    if bands:
        out = out[out["wifi_band"].isin(list(bands))]
    if environments:
        out = out[out["environment"].isin(list(environments))]

    if task == "single":
        out = out[out["number_of_users"].isin(list(users))]
        # Exactly one of the six user slots carries the activity label.
        filled = out[USER_ACTIVITY_COLS].apply(
            lambda r: sum(v not in ("", "nan") for v in r), axis=1
        )
        out = out[filled == 1]
    elif task == "multi":
        allowed = {u for u in users if u != "0"}
        out = out[out["number_of_users"].isin(sorted(allowed))]
    else:
        raise ValueError(f"unknown task {task!r}")

    out = out.reset_index(drop=True)
    if limit is not None:
        out = out.iloc[:limit].reset_index(drop=True)
    return out


def encode_labels(df: pd.DataFrame, task: str = "single") -> np.ndarray:
    """Encode the annotation rows.

    * single -> ``(N,)`` int64 class indices in ``ACTIVITIES`` order;
    * multi  -> ``(N, 9)`` float32 multi-hot matrix.
    """
    if task == "single":
        acts = df[USER_ACTIVITY_COLS].to_numpy()
        labels = []
        for row in acts:
            filled = [v for v in row if v not in ("", "nan")]
            labels.append(filled[0] if len(filled) == 1 else "nan")
        unknown = sorted(set(labels) - set(ACTIVITIES))
        if unknown:
            raise ValueError(f"unknown activities in annotation: {unknown}")
        return np.array([ACTIVITY_TO_INDEX[a] for a in labels], dtype=np.int64)

    acts = df[USER_ACTIVITY_COLS].to_numpy()
    y = np.zeros((len(df), len(ACTIVITIES)), dtype=np.float32)
    for i, row in enumerate(acts):
        for value in row:
            if value in ACTIVITY_TO_INDEX:
                y[i, ACTIVITY_TO_INDEX[value]] = 1.0
    return y


def build_meta(
    df: pd.DataFrame,
    task: str,
    *,
    fs: float,
    duration: float,
    native_fs: float,
) -> dict:
    """Create the JSON-serialisable metadata block stored next to the cache."""
    labels = encode_labels(df, task)
    return {
        "task": task,
        "n_samples": int(len(df)),
        "ids": df["label"].tolist(),
        # ``act_7_13`` -> recording session ``act_7``: clips of one session are
        # consecutive 3-s windows ~10 s apart, hence session-aware splitting is
        # required to avoid temporal leakage between train and test.
        "groups": df["label"].str.rsplit("_", n=1).str[0].tolist(),
        "labels": labels.tolist(),
        "class_names": ACTIVITIES,
        "environment": df["environment"].tolist(),
        "band": df["wifi_band"].tolist(),
        "num_users": df["number_of_users"].tolist(),
        "fs": fs,
        "duration": duration,
        "native_fs": native_fs,
        "seq_len": int(round(fs * duration)),
    }


def save_meta(meta: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def load_meta(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
