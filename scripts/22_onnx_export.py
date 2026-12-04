"""Export the best 2D-CNN to ONNX, quantize to INT8 and benchmark.

    python scripts/22_onnx_export.py

Compares PyTorch (from result.json), ONNX FP32 and ONNX INT8:
latency on one thread, model size, macro-F1 on the same test split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import (  # noqa: E402
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from sklearn.metrics import f1_score  # noqa: E402

from wimans_har.rigor.common import (  # noqa: E402
    load_meta_for_run,
    load_norm,
    load_run,
    load_splits,
    make_dataset,
    model_from_ckpt,
)
from wimans_har.rigor.report import md_table, write_md  # noqa: E402

# torch.onnx's dynamo exporter prints emoji status messages; the default
# Windows console code page (cp1251) cannot encode them and aborts the export.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        default=str(
            ROOT / "results" / "amp_butter__cnn2d__within_clip__s39"
        ),
    )
    p.add_argument("--cache", default=str(ROOT / "cache" / "main"))
    p.add_argument("--out", default=str(ROOT / "results_onnx"))
    p.add_argument("--n-calib", type=int, default=128)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--threads", type=int, default=1)
    return p.parse_args()


class Reader(CalibrationDataReader):
    def __init__(self, arrays: list[np.ndarray], input_name: str):
        self._items = [{"input": a} for a in arrays]

    def get_next(self):
        return self._items.pop(0) if self._items else None


def onnx_size_mb(path: Path) -> float:
    total = path.stat().st_size
    data = path.with_suffix(path.suffix + ".data")
    if data.exists():
        total += data.stat().st_size
    return total / 2**20


def bench_session(session, x, iters: int) -> dict:
    name = session.get_inputs()[0].name
    for _ in range(5):
        session.run(None, {name: x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def predict_session(session, dataset) -> tuple[np.ndarray, np.ndarray]:
    from torch.utils.data import DataLoader

    name = session.get_inputs()[0].name
    preds, ys = [], []
    for x, y in DataLoader(dataset, batch_size=128, shuffle=False):
        out = session.run(None, {name: x.numpy()})[0]
        preds.append(out.argmax(axis=1))
        ys.append(y.numpy())
    return np.concatenate(preds), np.concatenate(ys)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run)
    result, ckpt = load_run(run_dir)
    model = model_from_ckpt(ckpt)
    mean, std = load_norm(run_dir)
    meta = load_meta_for_run(args.cache)
    splits = load_splits(run_dir)
    seq_len, channels = ckpt["seq_len"], ckpt["channels"]
    class_names = ckpt["class_names"]

    dummy = torch.zeros(1, seq_len, channels, dtype=torch.float32)
    fp32_path = out / "model_fp32.onnx"
    int8_path = out / "model_int8.onnx"
    torch.onnx.export(
        model,
        dummy,
        fp32_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=True,
    )
    onnx.checker.check_model(str(fp32_path))

    # --- calibration / test data -----------------------------------------
    val_ds = make_dataset(args.cache, result["variant"], splits["val"], meta, mean, std)
    test_ds = make_dataset(args.cache, result["variant"], splits["test"], meta, mean, std)
    calib = []
    for i in range(min(args.n_calib, len(val_ds))):
        x, _ = val_ds[i]
        calib.append(x.numpy()[None, ...])

    # --- quantization ------------------------------------------------------
    quant_method = "static QDQ"
    try:
        quantize_static(
            str(fp32_path),
            str(int8_path),
            Reader(calib, "input"),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
    except Exception as exc:  # pragma: no cover - fallback
        print(f"[onnx] static quantization failed ({exc}); using dynamic")
        quant_method = "dynamic"
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    fp32_sess = ort.InferenceSession(
        str(fp32_path), opts, providers=["CPUExecutionProvider"]
    )
    int8_sess = ort.InferenceSession(
        str(int8_path), opts, providers=["CPUExecutionProvider"]
    )

    x = np.random.default_rng(0).normal(size=(1, seq_len, channels)).astype(np.float32)
    rows = []
    for name, sess, path in [
        ("ONNX FP32", fp32_sess, fp32_path),
        (f"ONNX INT8 ({quant_method})", int8_sess, int8_path),
    ]:
        pred, y = predict_session(sess, test_ds)
        rows.append(
            {
                "model": name,
                "latency_ms": bench_session(sess, x, args.iters)["mean_ms"],
                "size_mb": onnx_size_mb(path),
                "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
                "accuracy": float((pred == y).mean()),
            }
        )

    pt = {
        "model": "PyTorch FP32",
        "latency_ms": (result.get("bench") or {}).get("batch_1", {}).get("latency_mean_ms"),
        "size_mb": None,
        "macro_f1": result["test"]["macro_f1"],
        "accuracy": result["test"]["accuracy"],
    }
    rows.insert(0, pt)
    df = pd.DataFrame(rows)
    df.to_csv(out / "onnx_bench.csv", index=False)

    lines = ["# ONNX / INT8: размер и скорость", ""]
    lines.append(f"Запуск: `{result['run']}`; вход `(1, {seq_len}, {channels})`.")
    lines.append("")
    lines.append("Задержка измерена на 1 потоке CPU, batch = 1.")
    lines.append("")
    lines.append(md_table(df.set_index("model"), 4))
    lines.append("")
    lines.append(
        "INT8-модель проверена на том же тестовом наборе: падение macro-F1 "
        "показано в таблице. Если static-квантование не применяется к свёрткам "
        "полностью, используется dynamic fallback — это отмечено в названии."
    )
    lines.append("")
    int8_row = df[df["model"].str.contains("INT8")].iloc[0]
    fp32_row = df[df["model"] == "ONNX FP32"].iloc[0]
    loss = fp32_row["macro_f1"] - int8_row["macro_f1"]
    if loss >= 0:
        f1_text = f"и теряет {loss:.3f} macro-F1"
    else:
        f1_text = f"и получает {-loss:.3f} macro-F1"
    lines.append(
        "**Вывод.** INT8 даёт примерно "
        f"{fp32_row['size_mb'] / int8_row['size_mb']:.1f}-кратное сжатие "
        f"({int8_row['size_mb']:.2f} МБ против {fp32_row['size_mb']:.2f} МБ "
        "FP32), но на этом CPU QDQ-граф "
        f"{'медленнее' if int8_row['latency_ms'] > fp32_row['latency_ms'] else 'быстрее'} "
        f"FP32 ({int8_row['latency_ms']:.2f} против "
        f"{fp32_row['latency_ms']:.2f} мс) {f1_text}. Для "
        "микроконтроллера/NPU соотношение может быть другим — квантование "
        "нужно мерить на целевом устройстве, а не переносить вывод с CPU."
    )
    write_md(out / "ONNX.md", lines)
    print(df.to_string(index=False))
    print(f"[onnx] saved {out / 'ONNX.md'}")


if __name__ == "__main__":
    main()
