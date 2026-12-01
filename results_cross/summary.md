# Сводные результаты экспериментов

Всего запусков: **2**

## Macro-F1 на тестовой выборке

| variant | 2D-CNN |
| --- | --- |
| amp_butter | 0.3954 |
| amp_phase | 0.3997 |

## Задержка инференса, мс/окно (batch=1, CPU)

| variant | 2D-CNN |
| --- | --- |
| amp_butter | 2.82 |
| amp_phase | 2.93 |

## Число параметров

| variant | 2D-CNN |
| --- | --- |
| amp_butter | 65913 |
| amp_phase | 65913 |

## Все запуски

| run | variant | model_label | split | accuracy | macro_f1 | params | gflops | latency_b1_ms | train_s | epochs_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp_butter__cnn2d__cross_env__s39 | amp_butter | 2D-CNN | cross_env | 0.4141 | 0.3954 | 65913 | 0.0981 | 2.8161 | 508.8000 | 30 |
| amp_phase__cnn2d__cross_env__s39 | amp_phase | 2D-CNN | cross_env | 0.4049 | 0.3997 | 65913 | 0.1952 | 2.9261 | 948.4000 | 30 |