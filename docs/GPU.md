# GPU-ускорение обучения

## Что поддерживается

`wimans_har.engine.run_training` принимает `device`:

* `auto` — CUDA → DirectML → CPU (по умолчанию);
* `cpu` — принудительно CPU;
* `cuda` — NVIDIA CUDA;
* `directml` — AMD/Intel GPU на Windows через `torch-directml`.

Во всех режимах **latency для edge-устройства измеряется на CPU** после
обучения: GPU ускоряет только обучение, а не выдаёт «задержку на MCU».

```powershell
python scripts/30_band_models.py --bands 2.4 5 --seeds 39 40 41 42 43 `
    --split within --split-seed 39 --device auto --out results_band_within
```

Устройство записывается в `result.json`:
`hyperparameters.device = "privateuseone:0"` / `"cuda"` / `"cpu"`.

## NVIDIA

Нужен PyTorch с CUDA:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

`auto` сам выберет CUDA.

## AMD / Intel на Windows

Официальный путь — отдельное окружение с `torch-directml` (Python 3.10–3.12).
Пакет закреплён на PyTorch 2.4.1, поэтому **не ставится в основное окружение**
с `torch>=2.6`:

```powershell
py -3.10 -m venv .venv-dml
.\.venv-dml\Scripts\pip install torch-directml scipy pandas scikit-learn PyWavelets tqdm
.\.venv-dml\Scripts\python scripts\10_multiseed.py ... --device auto
```

`torch-directml` находится в maintenance mode; для RTX/новых AMD лучше CUDA
или Linux+ROCm. На Python 3.9 в `torch-directml 0.2.5` есть баг импорта
(`staticmethod` в default-аргументе), поэтому рекомендуется Python 3.10+.

## Замеры на этой машине

AMD Radeon RX 5500 XT 4 ГБ, Windows, `torch-directml 0.2.5`, batch 64:

| Задача | CPU, с/эпоха | DirectML, с/эпоха | Ускорение |
|---|---|---|---|
| mixed `within_clip`, 2494 окна | ~15.5–16.4 | ~8.4 | ~1.8× |
| mixed `within`, 2574 окна | ~16.5–17.0 | ~5.0–5.3 | ~3.1× |
| 5 ГГц `within`, 1089 окон | ~7.1–7.4 | ~2.4–2.7 | ~2.8× |

Это ускорение обучения, а не рост accuracy: GPU не меняет данные, модель или
протокол. Он позволяет быстрее прогнать больше seed'ов/эпох и получить более
узкие доверительные интервалы.
