# Streaming-инференс: скользящее окно

Модель: `amp_butter__cnn2d__within_clip__s39`. Поток собран из 12 тестовых клипов (по одному на класс), длина 36.0 с, окно 3 с, шаг 0.5 с. Это **демонстрация цикла инференса**, а не непрерывная запись: на стыках клипов возможны артефакты.

Точность по окнам: **0.3582** (67 предсказаний).

Только «устойчивые» окна, не задевающие стык клипов: **0.5833** (12 из 67). Разница — цена искусственных границ; в реальном непрерывном потоке их нет.

## Первые 20 предсказаний

| time_s | true | pred | confidence | boundary |
| --- | --- | --- | --- | --- |
| 1.5 | nothing | nothing | 0.4815 | False |
| 2.0 | nothing | nothing | 0.3994 | True |
| 2.5 | nothing | nothing | 0.6458 | True |
| 3.0 | walk | walk | 0.3347 | True |
| 3.5 | walk | walk | 0.5086 | True |
| 4.0 | walk | walk | 0.5863 | True |
| 4.5 | walk | walk | 0.5575 | False |
| 5.0 | walk | walk | 0.3723 | True |
| 5.5 | walk | walk | 0.2892 | True |
| 6.0 | rotation | walk | 0.2230 | True |
| 6.5 | rotation | walk | 0.3324 | True |
| 7.0 | rotation | walk | 0.3460 | True |
| 7.5 | rotation | walk | 0.2710 | False |
| 8.0 | rotation | walk | 0.1993 | True |
| 8.5 | rotation | sit_down | 0.2404 | True |
| 9.0 | jump | sit_down | 0.2579 | True |
| 9.5 | jump | lie_down | 0.1942 | True |
| 10.0 | jump | jump | 0.1632 | True |
| 10.5 | jump | jump | 0.1989 | False |
| 11.0 | jump | walk | 0.2052 | True |