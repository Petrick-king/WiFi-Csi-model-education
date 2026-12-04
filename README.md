# Классификация действий человека по Wi-Fi CSI — программная реализация курсовой

Реализация полного пайплайна исследования на академическом датасете **WiMANS**
(Imperial College London, 2024): цифровая фильтрация радиосигналов и
сравнительный анализ архитектур глубокого обучения по точности **и** скорости
инференса.

> Тема: «Исследование методов глубокого обучения для классификации действий
> человека на основе радиочастотных характеристик Wi-Fi CSI».

---

## 1. Что реализовано

| Блок курсовой | Где в коде | Что делает |
|---|---|---|
| Загрузка датасета, разметка | `wimans_har/annotations.py` | парсинг `annotation.csv`, 9 классов активности, single/multi-user задачи |
| Чтение сырого CSI | `wimans_har/csi_io.py` | комплексные матрицы канала Intel-5300 `(t, 3 rx, 3 tx, 30 поднесущих)` из `.mat` |
| Цифровая фильтрация | `wimans_har/dsp.py` | очистка фазы, фильтр Баттерворта, вейвлет-шумоподавление, ресемплинг по таймстампам |
| Кэш признаков | `wimans_har/cache.py` | однократная обработка 25 ГБ `.mat` → компактные `float16` массивы |
| Разбиение без утечек | `wimans_har/dataset.py` | clip-level для сопоставимости с бенчмарком + строгий session-level для проверки |
| Архитектуры | `wimans_har/models/` | 1D-CNN, 2D-CNN, CNN+LSTM, TCN |
| Обучение | `wimans_har/engine.py` | AdamW, cosine LR, early stopping, метрики, артефакты |
| Замер стоимости | `wimans_har/bench.py` | latency (batch 1/32), throughput, параметры, FLOPs |
| Отчёт | `scripts/04_report.py` | сводные таблицы, тепловая карта, Pareto-график, confusion matrix |

Скрипты: `scripts/01_build_cache.py` → `02_train.py` → `03_benchmark.py` →
`04_report.py`. Всё запускается одной командой `.\run_all.ps1`.

### Документация

| Файл | О чём |
|---|---|
| `README.md` | запуск, структура, результаты |
| `docs/ОГРАНИЧЕНИЯ_И_УГРОЗЫ.md` | construct/internal/external validity, честные границы выводов |
| `docs/GPU.md` | CUDA/DirectML, как включить GPU и что он ускоряет |
| `results/COMPARISON.md` | сопоставление с опубликованным бенчмарком и протоколами |
| `results/ERROR_ANALYSIS.md` | per-class F1, путаницы, калибровка, coverage |
| `results_robustness/ROBUSTNESS.md` | устойчивость к потерям пакетов, шуму и отказам каналов |
| `docs/ПЛАН_1X_ОТЧЁТ.md` | много seed'ов, робастность, transfer, сравнение с paper |
| `docs/ПЛАН_2X_ОТЧЁТ.md` | multi-user, open-set, ONNX/INT8, дистилляция, streaming |
| `results_seeds/STATS.md` | mean ± std и парные ΔF1 |
| `results_fixed_*/STATS.md` | fixed-split baseline (clip и within) |
| `results_fixed_*/ENSEMBLE.md` | ансамбль baseline на том же split |
| `results_multi/MULTIUSER.md` | метрики по числу людей |
| `results_openset/OPENSET.md` | AUROC/TPR для неизвестного действия |
| `results_onnx/ONNX.md` | ONNX FP32/INT8, latency, размер |
| `results_video/DISTILL.md` | видео-учитель → CSI-студент |
| `results_streaming/STREAMING.md` | скользящее окно |
| `results_band/BAND.md` | band-aware модели + TTA/ensemble |
| `results_band_within/BAND.md` | то же на строгом session-split |
| `docs/УЛУЧШЕНИЕ_ТОЧНОСТИ.md` | почему band-aware, протокол и цифры |

Личные учебные материалы (`ДЛЯ ЧЕГО ЭТО ВСЁ.md`, `docs/КАК_РАБОТАЕТ_WIFI_CSI.md`,
`docs/НАУЧНАЯ_НОВИЗНА.md`, `docs/ИНТЕРПРЕТАЦИЯ_РЕЗУЛЬТАТОВ.md`,
`results/ВЫВОДЫ.md`) остаются локально и **не входят в репозиторий** — они
перечислены в `.gitignore`.

---

## 2. Датасет

Используется **WiMANS** (лежит в `WiMANS/dataset`, 11 286 записей, 2.4 и 5 ГГц,
3 помещения: `classroom`, `meeting_room`, `empty_room`).

Почему это корректная замена Widar 3.0 / NTU-Fi из задания:

* в отличие от них, WiMANS — **мультипользовательский** датасет (0–5 человек
  одновременно), то есть более сложный и современный;
* в нём есть **сырой комплексный CSI** (`*.mat`), а не только амплитуда —
  это принципиально, потому что фаза нужна для выбранного направления
  научной новизны;
* три физических помещения позволяют отдельно проверить устойчивость модели
  к смене комнаты (`--split cross_env`);
* два диапазона (2.4/5 ГГц) дают дополнительную ось анализа.

**Основная задача:** классификация одного из 9 действий по 3-секундному окну
CSI (`jump`, `lie_down`, `nothing`, `pick_up`, `rotation`, `sit_down`,
`stand_up`, `walk`, `wave`). Выборка сбалансирована: 396 окон на класс,
3 564 окна суммарно (по одному человеку в кадре, оба диапазона, все комнаты).

Код поддерживает и мультипользовательскую задачу (`--task multi`,
multi-label на 9 активностей), но основные эксперименты курсовой — single-user.

> Важно: в аннотации действие одного человека может стоять в **любой** из
> шести колонок `user_i_activity` (слот соответствует месту в комнате), поэтому
> метка извлекается как единственная непустая ячейка, а не из `user_1_activity`.

---

## 3. Установка

```powershell
python -m pip install -r requirements.txt
# тесты и 2.x-эксперименты:
python -m pip install -r requirements-dev.txt -r requirements-extra.txt
```

Проверено на Python 3.14 / CPU, PyTorch 2.15 (GPU не нужен).

Опциональные зависимости для 2.x (ONNX/INT8, видео): `requirements-extra.txt`.
Тесты: `requirements-dev.txt`.

```powershell
python -m pytest
```

Быстрая проверка, что всё работает (одна комната, ~5 минут):

```powershell
.\run_all.ps1 -Quick
```

**GPU.** Обучение может идти на CUDA или DirectML:
`.\run_all.ps1 -Full -Device auto`. Latency всё равно измеряется на CPU,
потому что целевое устройство — edge CPU/NPU. Подробности и ограничения —
`docs/GPU.md`.

---

## 4. Полный пайплайн

### Шаг 1. Кэш признаков

```powershell
python scripts/01_build_cache.py --out cache/main --fs 50 --workers 10
```

Скрипт один раз читает сырые `.mat` и создаёт 4 варианта предобработки:

| Вариант | Каналов | Описание |
|---|---|---|
| `amp_raw` | 270 | только ресемплинг (baseline) |
| `amp_butter` | 270 | + Баттерворт 0.5–20 Гц |
| `amp_wavelet` | 270 | + вейвлет-шумоподавление (db4, VisuShrink) |
| `amp_phase` | 540 | Баттерворт-амплитуда + очищенная фаза |
| `phase_only` | 270 | только очищенная фаза (контрольный вариант) |

Размер кэша: ~290 МБ на амплитудный вариант, ~580 МБ на `amp_phase`.

### Шаг 2. Обучение

```powershell
# полная матрица 5 вариантов предобработки x 4 архитектуры
python scripts/02_train.py --cache cache/main `
    --variants amp_raw amp_butter amp_wavelet amp_phase phase_only `
    --models cnn1d cnn2d cnn_lstm tcn --epochs 30

# один запуск
python scripts/02_train.py --cache cache/main --variant amp_phase --model tcn

# проверка обобщения на новую комнату
python scripts/02_train.py --cache cache/main --variant amp_phase --model tcn `
    --split cross_env --test-env meeting_room
```

### Шаг 3. Замер скорости на «краевом» устройстве

```powershell
python scripts/03_benchmark.py --results results --threads 1
```

`--threads 1` эмулирует дешёвый одноядерный CPU (ESP32-класс / мини-ПК),
`--threads 8` — ноутбук.

### Шаг 4. Отчёт

```powershell
python scripts/04_report.py --results results
```

Получаются `results/summary.csv`, `results/summary.md` и графики в
`results/figures/`: тепловая карта macro-F1, Pareto «точность–задержка»,
кривые обучения, confusion matrix лучшей модели.

### Шаг 5. Иллюстрации для главы про фильтрацию

```powershell
python scripts/05_preprocess_demo.py --label act_1_2 --channel 40
```

Рисует 4 графика в `results/figures/preprocessing/`: снятие CFO/STO-тренда
фазы, сравнение амплитуды (raw / Баттерворт / вейвлет), спектральную
плотность мощности и очищенную фазу во времени.

### Шаг 6. Word-версии документов

```powershell
python scripts/07_md_to_docx.py
```

Конвертирует локальные `.md`-материалы (в том числе `ДЛЯ ЧЕГО ЭТО ВСЁ.md`,
`docs/КАК_РАБОТАЕТ_WIFI_CSI.md`, `docs/НАУЧНАЯ_НОВИЗНА.md`,
`results/ВЫВОДЫ.md`) в `.docx` с заголовками, списками и таблицами.
Сгенерированные `.docx` не коммитятся (см. `.gitignore`).

---

## 5. Цифровая обработка: что именно считается

### 5.1. Ресемплинг по таймстампам

Пакеты Intel-5300 приходят неравномерно (медианный интервал ~1 мс, но есть
пропуски до 10–15 мс), поэтому номер пакета — не время. Сигнал интерполируется
на равномерную сетку 1 кГц по `timestamp_low`, затем децимируется
anti-alias фильтром `resample_poly` до 50 Гц (окно 3 с → 150 отсчётов).
Первые 100 мс отбрасываются: АРУ приёмника ещё не установилась.

### 5.2. Очистка фазы (phase sanitization)

Наивное `unwrap(angle(H))` на реальных данных ломается: поднесущая в глубоком
замирании даёт случайную фазу, и один такой выброс добавляет ложный скачок
2π, который после `unwrap` сдвигает **все** последующие поднесущие. Поэтому
фаза восстанавливается из ограниченных разностей соседних поднесущих:

```
d[s] = angle( H[s+1] * conj(H[s]) )        # |d| <= pi, ошибка не накапливается
phi[0] = angle(H[0]),  phi[s+1] = phi[s] + d[s]
```

Разности, задевающие поднесущую с `|H| < 0.2 * median(|H|)`, заменяются
линейной интерполяцией между соседними валидными значениями. Затем для каждой
пары антенн и каждого пакета МНК с весами `|H|^2` (обратная дисперсия фазового
шума) оценивается линейный тренд и вычитается:

```
phi(s) = a*s + b,   s = 0..29
phi_clean(s) = phi(s) - (a*s + b)
```

Свободный член `b` соответствует CFO (расстройке несущей), наклон `a` — STO
(рассогласованию частоты дискретизации). После этого остаётся фазовая
компонента, вызванная движением, и она фильтруется полосовым фильтром.
Иллюстрация — `results/figures/preprocessing/phase_sanitization_subcarriers.png`.

### 5.3. Баттерворт

Zero-phase (`sosfiltfilt`, order 4, 0.5–20 Гц) — убирает медленный дрейф
(дыхание/температура/АРУ) и высокочастотный шум, не сдвигая фазу сигнала.

### 5.4. Вейвлеты

`pywt.wavedec(db4, level=4)`, мягкий порог по универсальному правилу
Donoho–Johnstone: `T = sigma * sqrt(2 ln N)`, где `sigma` — робастная оценка
шума по МАД самого детального уровня. В отличие от Баттерворта, вейвлет
сохраняет форму переходных процессов (прыжок, вставание).

У всех вариантов дополнительно вычитается постоянная составляющая канала
(static path loss) — чтобы сравнение изолировало именно метод шумоподавления.

---

## 6. Архитектуры

| Модель | Идея | Параметры (270 каналов) |
|---|---|---|
| `cnn1d` | три strided 1D-свёртки по времени + avg/max pooling | ~330 тыс. |
| `cnn2d` | 2D-свёртки по «изображению» время × 270 потоков CSI | ~66 тыс. |
| `cnn_lstm` | CNN-фронтенд + двунаправленный LSTM + bypass свёрточных признаков | ~0.5 млн |
| `tcn` | strided stem + dilated causal convolutions (d = 1,2,4,8) + residual | ~0.5 млн |

Все модели получают вход `(batch, 150, C)`; для `amp_phase` `C = 540`.

---

## 7. Методическая корректность

* **Два протокола разбиения.** Случайное разбиение по окнам
  (`--split within_clip`) повторяет протокол оригинального бенчмарка WiMANS и
  используется в основной таблице для сопоставимости. Более строгий режим
  (`--split within`) относит целые сессии записи (`act_7_*`) в train/val/test
  и показывает, насколько модель деградирует при смене условий записи; он
  используется как проверка робастности.
* **Нормировка только по train.** Среднее и СКО каждого канала считаются
  исключительно на обучающей части и сохраняются в `norm_stats.npz`.
* **Early stopping по validation macro-F1**, тест не участвует в выборе модели.
* **Аугментация только в train:** сдвиг по времени ±10 %, гауссов шум,
  dropout случайных каналов (имитация нестабильных поднесущих).
* **Фиксированные seed** и сохранение сплитов в `split.json` — эксперимент
  воспроизводим.

---

## 8. Структура проекта

```
WiFi csi WIMANS/
├── WiMANS/dataset/              # исходный датасет (не изменяется)
├── wimans_har/
│   ├── annotations.py           # разметка, метки, сессии
│   ├── csi_io.py                # чтение .mat
│   ├── dsp.py                   # фильтрация, очистка фазы, ресемплинг
│   ├── cache.py                 # построение кэша
│   ├── dataset.py               # сплиты, нормировка, Dataset, аугментация
│   ├── models/                  # 4 архитектуры
│   ├── engine.py                # обучение и артефакты
│   ├── inference.py             # инференс одного .mat (raw → класс)
│   ├── bench.py                 # latency / FLOPs / параметры
│   ├── metrics.py               # accuracy, macro-F1, confusion matrix
│   ├── rigor/                   # доп. эксперименты (seeds, robustness, transfer)
│   └── utils.py                 # seed, логи, JSON
├── scripts/                     # 01 cache → 02 train → 03 bench → 04 report → 05 demo → 07 docx → 10-16 rigor → 20-32 applied
├── results/                     # summary.md, COMPARISON.md, ERROR_ANALYSIS.md, figures/
├── results_seeds/               # multi-seed прогоны и STATS.md
├── results_robustness/          # кривые устойчивости
├── results_transfer/            # адаптация к новой комнате
├── docs/ОГРАНИЧЕНИЯ_И_УГРОЗЫ.md # границы выводов (валидность)
├── run_all.ps1
└── requirements.txt
```

Личные учебные материалы (`docs/КАК_РАБОТАЕТ_WIFI_CSI.md`,
`docs/НАУЧНАЯ_НОВИЗНА.md`, `docs/ИНТЕРПРЕТАЦИЯ_РЕЗУЛЬТАТОВ.md`,
`ДЛЯ ЧЕГО ЭТО ВСЁ.md`, `results/ВЫВОДЫ.md`) лежат локально и в репозиторий
не входят.

---

## 9. Артефакты одного запуска

`results/<variant>__<model>__<split>__s<seed>/`:

| Файл | Содержание |
|---|---|
| `result.json` | все метрики, гиперпараметры, benchmark, размеры сплитов |
| `history.json` | loss/F1 по эпохам |
| `model.pt` | веса + конфигурация модели |
| `predictions.npz` | предсказания на тесте |
| `norm_stats.npz` | mean/std каналов (для инференса) |
| `classification_report.txt` | precision/recall/F1 по классам |
| `bench_t1.json` | latency при 1 потоке (после `03_benchmark.py`) |

### 9.1. Инференс по одному `.mat`

```powershell
python scripts/32_predict.py `
    --run results_band/amp_butter__cnn2d__b5__s39 `
    --mat WiMANS/dataset/.../act_7_1.mat --topk 3 --tta
```

Скрипт берёт ровно тот preprocessing, который записан в `cache/meta.json`
запуска, применяет `norm_stats.npz` и печатает класс с вероятностями.
То же самое из Python:

```python
from wimans_har.inference import predict_mat
pred = predict_mat("capture.mat", "results_band/.../s39", topk=3)
```

Это инференс одного окна, а не потоковый демонстратор; для потока см.
`24_streaming_demo.py`.

---

## 10. Результаты (уже получены)

Полная матрица 5×4 обучена, задержки измерены на 1 потоке CPU. Сводка —
`results/summary.md`, графики — `results/figures/`, разбор ошибок —
`results/ERROR_ANALYSIS.md`, сравнение с paper-протоколом —
`results/COMPARISON.md`, устойчивость — `results_robustness/ROBUSTNESS.md`.

| Предобработка | средний macro-F1 (1 seed) | лучшая модель |
|---|---|---|
| `amp_butter` | **0.463** | 2D-CNN: 0.495 @ 3.0 мс |
| `amp_phase` | 0.408 | 2D-CNN: 0.495 @ 5.7 мс |
| `phase_only` | 0.365 | 2D-CNN: 0.458 @ 3.2 мс |
| `amp_raw` | 0.233 | 2D-CNN: 0.333 |
| `amp_wavelet` | 0.217 | 2D-CNN: 0.261 |

**Важно: это один seed (39).** Многосидовый эксперимент показывает, что
разброс между seed'ами большой, поэтому headline-число 0.495 оптимистично:

| Конфигурация | macro-F1, mean ± std |
|---|---|
| `amp_butter` + 2D-CNN (5 seed'ов) | **0.4630 ± 0.0231** |
| `amp_phase` + 2D-CNN (3 seed'а) | **0.4707 ± 0.0363** |
| `amp_butter` + 1D-CNN (3 seed'а) | **0.4057 ± 0.0333** |
| `amp_phase` + 1D-CNN (3 seed'а) | **0.3375 ± 0.0050** |

Парная разность «фаза − Баттерворт»: **+0.0092 ± 0.0178** у 2D-CNN и
**−0.0681 ± 0.0283** у 1D-CNN. То есть вклад фазы **зависит от
архитектуры**: у 2D-CNN небольшой положительный, но меньше разброса; у
1D-CNN устойчиво отрицательный. Подробности — `results_seeds/STATS.md`.

### Band-aware модели (улучшение точности)

Анализ ошибок показал двукратный разрыв: 5 ГГц — 0.65, 2.4 ГГц — 0.34.
Поэтому обучены отдельные 2D-CNN на каждый диапазон (NIC знает канал, так
что маршрутизация реализуема), 5 seed'ов, TTA и ансамбль:

| Режим | macro-F1 |
|---|---|
| mixed-band baseline (`amp_butter` + 2D-CNN, 5 seed'ов, разные split'ы) | 0.4630 ± 0.0231 |
| mixed-band baseline, fixed split `within_clip` (5 seed'ов) | 0.4632 ± 0.0195 |
| mixed-band baseline, fixed split `within` (10 seed'ов) | 0.5029 ± 0.0178 |
| band-aware, оба диапазона (`within_clip`, без TTA) | 0.5320 ± 0.0290 |
| band-aware, оба диапазона (`within_clip`, +TTA) | 0.5275 ± 0.0239 |
| band-aware + TTA + ensemble (`within_clip`) | **0.5439** |
| **5 ГГц, одна модель (`within_clip`, без TTA)** | **0.7471 ± 0.0143** |
| **5 ГГц, одна модель + TTA (`within_clip`)** | **0.7533 ± 0.0135** |
| **5 ГГц, ensemble + TTA (`within_clip`)** | **0.7742** |
| 2.4 ГГц + TTA (`within_clip`) | 0.2775 ± 0.0563 |
| **5 ГГц, одна модель + TTA (строгий `within`, 10 seed'ов)** | **0.7734 ± 0.0203** |
| **5 ГГц, ensemble + TTA (строгий `within`, 10 seed'ов)** | **0.7913** |
| band-aware, оба + TTA (строгий `within`, 10 seed'ов) | **0.5774 ± 0.0212** |
| band-aware + ensemble + TTA (строгий `within`, 10 seed'ов) | **0.6017** |
| 2.4 ГГц + TTA (строгий `within`, 10 seed'ов) | 0.2529 ± 0.0411 |

Важно: 5 ГГц-результат **устойчив к строгому session-split** (0.773 против
0.753 на clip split), то есть 0.75 — не следствие утечки соседних окон.
Dual-band на строгом split выше (0.577), но это другой тест-набор, поэтому
сравнивать 0.577 и 0.5275 напрямую нельзя. Сравнение с baseline на одном
протоколе: на `within` baseline 0.5029 ± 0.0178 (10 seed'ов), band-aware
single + TTA 0.5774 (**+7.5 п.п.**); baseline ensemble + TTA 0.4791, band-aware
ensemble + TTA 0.6017 (**+12.3 п.п.**); парный ΔF1 = +0.0615 ± 0.0263,
Wilcoxon **p = 0.002**. На `within_clip` fixed-split baseline 0.4632 ± 0.0195
(5 seed'ов), band-aware single без TTA 0.5320 (**+6.9 п.п.**), single + TTA
0.5275 (**+6.4 п.п.**); ensemble baseline +TTA 0.4504, band-aware ensemble + TTA
0.5439 (**+9.3 п.п.**). Сравнивать нужно single-vs-single и ensemble-vs-ensemble
(`results_fixed_clip/ENSEMBLE.md`).
Смешанное число 0.4630 — 5 разных split'ов, его нельзя вычитать из 0.5275
напрямую (но fixed-split среднее случайно совпало: 0.4632).

5 ГГц — сильный режим для современных роутеров; 2.4 ГГц остаётся узким
местом из-за потерь пакетов и помех. Подробности — `results_band/BAND.md` и
`results_band_within/BAND.md`.

Ключевое: полосовая фильтрация даёт больший прирост, чем смена архитектуры;
фаза информативна сама по себе, но её конкатенация с амплитудой не окупается;
оптимум по Парето — `amp_butter` + 2D-CNN.

---

## 11. Дополнительные эксперименты (ветки `rigor-1x` / `rigor-2x`)

Скрипты ниже не входят в базовый пайплайн и не меняют его поведение; они
читают уже готовые артефакты `results/`.

### 11.1. Ветка `rigor-1x`: строгость и устойчивость

| Скрипт | Что делает | Результат |
|---|---|---|
| `10_multiseed.py` | 5 seed'ов (butter) / 3 (phase); опционально fixed split | `results_seeds/`, `results_fixed_*/` |
| `11_stats.py` | mean ± std, bootstrap CI, парные ΔF1 | `results_seeds/STATS.md` |
| `12_robustness.py` | потери пакетов, шум, отказ каналов | `results_robustness/ROBUSTNESS.md` |
| `13_transfer.py` | TTN + кривая дообучения в новой комнате | `results_transfer/TRANSFER.md` |
| `14_published_compare.py` | таблица различий с paper-протоколом | `results/COMPARISON.md` |
| `15_error_analysis.py` | ошибки, калибровка, coverage | `results/ERROR_ANALYSIS.md` |
| `16_ensemble.py` | ансамбль baseline на том же fixed split | `results_fixed_*/ENSEMBLE.md` |

Пример полного прогона:

```powershell
python scripts/10_multiseed.py --variants amp_butter amp_phase --models cnn2d --seeds 39 40 41 42 43 --split-seed 39
python scripts/11_stats.py
python scripts/12_robustness.py
python scripts/13_transfer.py
python scripts/14_published_compare.py
python scripts/15_error_analysis.py
python scripts/16_ensemble.py --results results_fixed_clip
python scripts/16_ensemble.py --results results_fixed_within
```

### 11.2. Ветка `rigor-2x`: прикладные направления

| Скрипт | Что делает | Результат |
|---|---|---|
| `20_multiuser.py` | метрики по числу людей (1–5) | `results_multi/MULTIUSER.md` |
| `21_openset.py` | неизвестное действие: AUROC, TPR@FPR5 | `results_openset/OPENSET.md` |
| `22_onnx_export.py` | ONNX FP32 + INT8, latency/размер | `results_onnx/ONNX.md` |
| `23_video_distill.py` | видео-учитель → CSI-студент | `results_video/DISTILL.md` |
| `24_streaming_demo.py` | скользящее окно по потоку | `results_streaming/STREAMING.md` |
| `30_band_models.py` | отдельные модели на 2.4/5 ГГц, 5 seed'ов, оба split-протокола | `results_band/`, `results_band_within/` |
| `31_band_eval.py` | merged/TTA/ensemble, plain vs TTA | `results_band/BAND.md` |
| `32_predict.py` | инференс одного raw `.mat` | stdout |

Ключевые результаты 2.x:

* multi-user: CNN+LSTM micro-F1 **0.576** против 0.450 у 2D-CNN;
* open-set: confidence-based rejection **не работает** (AUROC 0.49–0.68,
  TPR@FPR5 ≤ 14 %); Mahalanobis по логитам не лучше;
* ONNX INT8: сжатие ~2.8× (0.10 МБ), но на CPU медленнее и −4 п.п. F1;
* video→CSI: лёгкий видео-учитель (0.38) слабее CSI (0.495), прироста нет;
* streaming: 0.583 на «устойчивых» окнах, 0.358 с учётом стыков клипов.

---

## 12. Что можно расширить

1. **6–8 seed'ов** для корректных p-value (сейчас 5 seed'ов для butter и
   3 для phase — этого мало для Уилкоксона).
2. **Сильный видео-учитель** (R3D-18/Swin на 1080p) для дистилляции; текущий
   64×64 CNN слишком слаб.
3. **Unknown-класс / distance-based OOD** вместо confidence-based rejection.
4. **Другое железо** (ESP32/Atheros) и пилот в реальных квартирах.
5. **INT8 на целевом MCU/NPU** — на CPU QDQ не даёт ускорения.

---

## 13. Репозиторий и откат

* `main` — базовый пайплайн и матрица 5×4;
* `rigor-1x` — строгость и устойчивость (seed'ы, robustness, transfer,
  error analysis);
* `rigor-2x` — прикладные направления (multi-user, open-set, ONNX, video,
  streaming).

Личные учебные материалы и сгенерированные `.docx` в репозиторий не входят
(см. `.gitignore`); они остаются локально.

Откатиться на базовое состояние:

```powershell
git checkout main        # код без экспериментов rigor
git checkout rigor-1x    # вернуться к дополнительным экспериментам
```

Новые файлы лежат в `wimans_har/rigor/` и `scripts/10…15`, поэтому базовый
код не затрагивается.
