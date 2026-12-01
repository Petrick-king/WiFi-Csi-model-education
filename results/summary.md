# Сводные результаты экспериментов

Всего запусков: **20**

## Macro-F1 на тестовой выборке

| variant | 1D-CNN | 2D-CNN | CNN+LSTM | TCN |
| --- | --- | --- | --- | --- |
| amp_butter | 0.4411 | 0.4950 | 0.4779 | 0.4382 |
| amp_phase | 0.3411 | 0.4952 | 0.4288 | 0.3677 |
| amp_raw | 0.2532 | 0.3332 | 0.2864 | 0.0602 |
| amp_wavelet | 0.2365 | 0.2605 | 0.2469 | 0.1222 |
| phase_only | 0.3206 | 0.4580 | 0.3236 | 0.3577 |

## Задержка инференса, мс/окно (batch=1, CPU)

| variant | 1D-CNN | 2D-CNN | CNN+LSTM | TCN |
| --- | --- | --- | --- | --- |
| amp_butter | 2.57 | 3.01 | 4.00 | 7.25 |
| amp_phase | 6.95 | 5.73 | 8.23 | 12.42 |
| amp_raw | 2.26 | 2.66 | 3.06 | 8.11 |
| amp_wavelet | 4.26 | 3.17 | 6.78 | 8.30 |
| phase_only | 2.19 | 3.15 | 4.05 | 7.84 |

## Число параметров

| variant | 1D-CNN | 2D-CNN | CNN+LSTM | TCN |
| --- | --- | --- | --- | --- |
| amp_butter | 330021 | 65913 | 528165 | 476901 |
| amp_phase | 486081 | 65913 | 684225 | 710721 |
| amp_raw | 330021 | 65913 | 528165 | 476901 |
| amp_wavelet | 330021 | 65913 | 528165 | 476901 |
| phase_only | 330021 | 65913 | 528165 | 476901 |

## Все запуски

| run | variant | model_label | split | accuracy | macro_f1 | params | gflops | latency_b1_ms | train_s | epochs_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amp_butter__cnn1d__within_clip__s39 | amp_butter | 1D-CNN | within_clip | 0.4393 | 0.4411 | 330021 | 0.0309 | 2.5743 | 252.6000 | 30 |
| amp_butter__cnn2d__within_clip__s39 | amp_butter | 2D-CNN | within_clip | 0.5047 | 0.4950 | 65913 | 0.0981 | 3.0067 | 507.7000 | 30 |
| amp_butter__cnn_lstm__within_clip__s39 | amp_butter | CNN+LSTM | within_clip | 0.4841 | 0.4779 | 528165 | 0.0309 | 4.0007 | 251.2000 | 30 |
| amp_butter__tcn__within_clip__s39 | amp_butter | TCN | within_clip | 0.4411 | 0.4382 | 476901 | 0.0715 | 7.2541 | 481.7000 | 30 |
| amp_phase__cnn1d__within_clip__s39 | amp_phase | 1D-CNN | within_clip | 0.3477 | 0.3411 | 486081 | 0.0542 | 6.9487 | 300.6000 | 20 |
| amp_phase__cnn2d__within_clip__s39 | amp_phase | 2D-CNN | within_clip | 0.5009 | 0.4952 | 65913 | 0.1952 | 5.7299 | 1129.3000 | 30 |
| amp_phase__cnn_lstm__within_clip__s39 | amp_phase | CNN+LSTM | within_clip | 0.4336 | 0.4288 | 684225 | 0.0542 | 8.2346 | 462.5000 | 30 |
| amp_phase__tcn__within_clip__s39 | amp_phase | TCN | within_clip | 0.3682 | 0.3677 | 710721 | 0.1065 | 12.4232 | 772.2000 | 29 |
| amp_raw__cnn1d__within_clip__s39 | amp_raw | 1D-CNN | within_clip | 0.2710 | 0.2532 | 330021 | 0.0309 | 2.2618 | 210.4000 | 30 |
| amp_raw__cnn2d__within_clip__s39 | amp_raw | 2D-CNN | within_clip | 0.3626 | 0.3332 | 65913 | 0.0981 | 2.6554 | 422.5000 | 25 |
| amp_raw__cnn_lstm__within_clip__s39 | amp_raw | CNN+LSTM | within_clip | 0.3103 | 0.2864 | 528165 | 0.0309 | 3.0603 | 249.0000 | 30 |
| amp_raw__tcn__within_clip__s39 | amp_raw | TCN | within_clip | 0.1103 | 0.0602 | 476901 | 0.0715 | 8.1051 | 273.3000 | 17 |
| amp_wavelet__cnn1d__within_clip__s39 | amp_wavelet | 1D-CNN | within_clip | 0.2542 | 0.2365 | 330021 | 0.0309 | 4.2599 | 242.8000 | 30 |
| amp_wavelet__cnn2d__within_clip__s39 | amp_wavelet | 2D-CNN | within_clip | 0.2991 | 0.2605 | 65913 | 0.0981 | 3.1696 | 492.4000 | 30 |
| amp_wavelet__cnn_lstm__within_clip__s39 | amp_wavelet | CNN+LSTM | within_clip | 0.2692 | 0.2469 | 528165 | 0.0309 | 6.7783 | 250.0000 | 30 |
| amp_wavelet__tcn__within_clip__s39 | amp_wavelet | TCN | within_clip | 0.1738 | 0.1222 | 476901 | 0.0715 | 8.3034 | 578.7000 | 30 |
| phase_only__cnn1d__within_clip__s39 | phase_only | 1D-CNN | within_clip | 0.3159 | 0.3206 | 330021 | 0.0309 | 2.1948 | 228.1000 | 30 |
| phase_only__cnn2d__within_clip__s39 | phase_only | 2D-CNN | within_clip | 0.4654 | 0.4580 | 65913 | 0.0981 | 3.1548 | 641.6000 | 30 |
| phase_only__cnn_lstm__within_clip__s39 | phase_only | CNN+LSTM | within_clip | 0.3252 | 0.3236 | 528165 | 0.0309 | 4.0500 | 299.4000 | 30 |
| phase_only__tcn__within_clip__s39 | phase_only | TCN | within_clip | 0.3570 | 0.3577 | 476901 | 0.0715 | 7.8374 | 621.7000 | 30 |