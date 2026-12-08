# Классические и последовательные модели сравнения на выборке M100 (апрель 2022) — согласованный CPU-протокол

**Цель:** сравнить спайковую (`m100_cpu_altai`) и гибридную (`m100_cpu_hybrid_v2`) модели KNP с классическими и последовательными моделями прогнозирования на строго одинаковых 3 CPU-признаках, единой цели `ΔT_cpu`, единых границах непрерывных сегментов, согласованной калибровке `T_base` и без использования `test` при подборе моделей.

- **Скрипт обучения и инференса:** [`../src/train_m100_classics.py`](../src/train_m100_classics.py) (тесты: [`../tests/test_train_m100_classics.py`](../tests/test_train_m100_classics.py))
- **Модели сравнения KNP:** [`../src/train_m100_cpu.py`](../src/train_m100_cpu.py) (`m100_cpu_altai`) и [`../src/train_m100_hybrid_v2.py`](../src/train_m100_hybrid_v2.py) (`m100_cpu_hybrid_v2`)
- **Формат файлов прогнозов:** [`PREDICTIONS_FORMAT.md`](PREDICTIONS_FORMAT.md)
- **Версия классического пакета:** `cpu-classics-m100-2022-04-v1` (код обучения: `git:a0882ff`)
- **Локальный архив сборки:** `runs/m100_cpu_classics_bundle.zip` (`84 053 610` байт, `80.16 МБ`, `74` файла, `sha256:b18a0429a7089a17e34dc8c2a6ac69e9964b2f7348fe80e2f1a6fce9be040d0d`; после загрузки на облачный диск сверяется по SHA-256).

> Ранее раскрытые результаты старого 10-датчикового бенчмарка и тестовых сплитов (`test_time`/`test_nodes`) зафиксированы как просмотренные и исключены из выбора моделей, признаков и гиперпараметров. Старые результаты с 10 датчиками в данную таблицу не переносятся.

---

## 1. Сводная таблица на `validation` (CPU, °C)

Оценка рассчитана строго на `val.parquet` (19–22 апреля 2022, 14 узлов M100: `80 626` валидных минутных пар). По всем 12 строкам программно проверено точное совпадение множества ключей `(device_id, timestamp, target_timestamp)`, истинных дельт `true_delta_cpu_temp_c` и базовой планки `persistence` (`MAE₀ = 0.38234 °C`, `RMSE₀ = 0.90991 °C`). Средняя знаковая ошибка (`Bias`) считается как `mean(pred_delta - true_delta)`.

| Модель | Семейство | Версия | Прогнозов | CPU MAE (°C) | CPU RMSE (°C) | MAE/MAE₀ | RMSE/RMSE₀ | Bias (°C/мин) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `persistence` | Δ=0 (планка) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3823 | 0.9099 | 1.0000 | 1.0000 | +0.0003 |
| `ridge` | Линейная (Ridge) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3904 | 0.8989 | 1.0211 | 0.9879 | +0.0176 |
| `histgbdt_mse` | Бустинг (HistGBDT MSE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3687 | 0.8333 | 0.9642 | 0.9158 | +0.0027 |
| `histgbdt_mae` | Бустинг (HistGBDT MAE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3557 | 0.8273 | 0.9302 | 0.9093 | +0.0012 |
| `gru_mse` | Рекуррентная (GRU MSE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3376 | 0.7629 | 0.8829 | 0.8385 | -0.0071 |
| `gru_mae` | Рекуррентная (GRU MAE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3132 | 0.7630 | 0.8192 | 0.8385 | -0.0099 |
| `lstm_mse` | Рекуррентная (LSTM MSE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3411 | 0.7843 | 0.8922 | 0.8620 | +0.0016 |
| `lstm_mae` | Рекуррентная (LSTM MAE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3139 | 0.7603 | 0.8211 | 0.8355 | -0.0013 |
| `transformer_mse` | Трансформер (Transformer MSE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3602 | 0.8058 | 0.9422 | 0.8856 | +0.0250 |
| `transformer_mae` | Трансформер (Transformer MAE) | `cpu-classics-m100-2022-04-v1` | 80626 | 0.3303 | 0.7912 | 0.8638 | 0.8695 | +0.0002 |
| `m100_cpu_altai` | Спайковая SNN (AltAILIF) | `knp-cpu-altai` | 80626 | 0.3776 | 0.8743 | 0.9877 | 0.9609 | +0.0019 |
| `m100_cpu_hybrid_v2` | Гибрид CNN+SNN (v2, ONNX+AltAI) | `knp-cpu-hybrid-v2` | 80626 | 0.3402 | 0.7997 | 0.8899 | 0.8789 | +0.0164 |

*Примечание по валидации:* для `ridge` на `val.parquet` подбирался `alpha = 100000.0`; для `gru_{mse,mae}`, `lstm_{mse,mae}` и `transformer_{mse,mae}` ранняя остановка выполнялась по `val.parquet`; для `m100_cpu_altai` и `m100_cpu_hybrid_v2` использованы экспортированные модели, где лучшая QAT-эпоха (`1`) выбрана по `validation RMSE` (`torch_vs_numpy_mismatched_spikes = 0`, для гибрида дополнительно `onnx_vs_torch_host_mismatched_spikes = 0`).

### Выводы по `validation` (на одном 3-сигнальном CPU-протоколе)
1. **`m100_cpu_altai`:** спайковая сеть без хостовой нейросети обходит `persistence` по обеим ошибкам (`0.3776` vs `0.3823` MAE; `0.8743` vs `0.9099` RMSE) и превосходит линейную `ridge` (`0.3904` MAE, `0.8989` RMSE).
2. **`m100_cpu_hybrid_v2`:** гибридная модель (экспорт ONNX + квантованное спайковое ядро AltAI + декодер) с MAE `0.3402` °C и RMSE `0.7997` °C опережает оба варианта бустинга `HistGBDT` (`0.3557–0.3687` MAE, `0.8273–0.8333` RMSE) и `transformer_mse` (`0.3602` MAE, `0.8058` RMSE).
3. **Последовательные `float32`-модели (`GRU`, `LSTM`, `Transformer MAE`):** задают верхнюю планку точности (`gru_mae`: `0.3132` MAE; `lstm_mae`: `0.3139` MAE, `0.7603` RMSE; `transformer_mae`: `0.3303` MAE, `0.7912` RMSE). У `ridge` на `validation` введение `T_base` и 3 CPU-признаков дало MAE `0.3904` °C при почти нулевом общем смещении у нелинейных MAE-моделей (`bias` от `-0.0099` до `+0.0019` °C/мин).

---

## 2. Единый CPU-протокол и правило калибровки `T_base`

- **Входные сигналы (3 общих датчика -> 9 признаков):**
  1. `cpu_temp_rel_c = cpu_temp_c − T_base`,
  2. `cpu_util_pct`,
  3. `mem_used_pct`.
  Для классики строятся `[x(t), Δx(t), obs_mask(t)]` строго внутри непрерывных минутных сегментов (`elapsed == 60 с`, без дубликатов времени). При пропуске входного датчика `obs_mask = 0`, история дельт сбрасывается (для `HistGBDT` сохраняется `NaN`, для `Ridge`/`GRU`/`LSTM`/`Transformer` нормализованные `[x_ffill, dx_ffill]` умножаются на `obs_mask` / `obs_delta`).
- **Цель:** `ΔT_cpu(t) = target_cpu_temp_c(t) − cpu_temp_c(t)` на `t + 1 мин`, только при наличии обоих исходных замеров на индексах `0..T-2` внутри непрерывного сегмента.
- **Калибровка `T_base` (`cal-v1`, окно `30` мин, минимум `15` наблюдаемых минутных температур):**
  - **Известные узлы (`train`, `val`, `test_time`):** `T_base` — медиана наблюдаемой `cpu_temp_c` данного узла строго на `train.parquet` (идентично `train_m100_cpu.py` и `train_m100_hybrid_v2.py`).
  - **Новые узлы M100 (`test_nodes`: `m100-30`, `m100-338`, `m100-796`, `m100-864`):** начальный интервал `[start, start + 30 мин)` (`30` наблюдений на каждый узел) используется только для заморозки `T_base`; калибровочные строки и граничный переход `cutoff − 1 мин -> cutoff` исключены из прогноза (после калибровки: `45 960` строк, `45 956` валидных пар, по `11 489` на узел).
  - **ПК (`pc1`, `pc2` от 07.12, `pc3`, `pc4`):** для каждого ПК используется строго предшествующая калибровочная сессия без forward-fill (`fill_limit=0`), оценка выполняется только на последующей экспериментальной сессии:
    - `pc1`: калибровка `pc1_20261205_082648` (`20` набл., `T_base = 46.9 °C`) -> `pc1_20261205_084649` (`35` мин, `32` пары),
    - `pc2`: калибровка `pc2_20261207_091201` (`30` набл., `T_base = 62.3 °C`) -> `pc2_20261207_094324` (`46` мин, `45` пар),
    - `pc3`: калибровка `pc3_20261205_091546` (`19` набл., `T_base = 52.4 °C`) -> `pc3_20261205_115141` (`46` мин, `44` пары),
    - `pc4` (без GPU): калибровка `pc4_20261204_172051` (`29` набл., `T_base = 54.6 °C`) -> `pc4_20261204_175100` (`29` мин, `27` пар; `gpu_pairs = 0`).
    Итого по ПК: `156` минутных строк, `148` валидных пар, `0` дубликатов `(device_id, timestamp)`.
- **Без подглядывания в `test`:** `test_time.parquet`, `test_nodes.parquet` и записи ПК использованы исключительно для прямого forward-инференса; их метрики не вычислялись и не публиковались.

---

## 3. Состав пакета и команды воспроизведения

В пакете `runs/m100_cpu_classics_bundle` (`runs/m100_cpu_classics_bundle.zip`, `74` файла) находятся:
- `models/`: `ridge.joblib`, `histgbdt_{mse,mae}.joblib`, `gru_{mse,mae}.pt`, `lstm_{mse,mae}.pt`, `transformer_{mse,mae}.pt`, `preprocessing.npz`, `model_versions.json`;
- `predictions/<model>/{val,test_time,test_nodes,pc}.parquet`: `48` файлов прогнозов (12 моделей × 4 сплита) в 18-колоночной схеме [`PREDICTIONS_FORMAT.md`](PREDICTIONS_FORMAT.md);
- `calibration_manifest.csv`, `calibration_manifest.json`, `pc_sessions.csv`, `pc_inputs_1min/*.csv`;
- `validation_metrics.md`, `validation_metrics.csv`, `validation_summary.json`.

```bash
# 1. Обучение моделей KNP (m100_cpu_altai и m100_cpu_hybrid_v2)
python packages/knp_forecast/src/train_m100_cpu.py --data data/m100_apr2022 --output runs/m100_cpu_altai
python packages/knp_forecast/src/train_m100_hybrid_v2.py --data data/m100_apr2022 --output runs/m100_cpu_hybrid_v2

# 2. Обучение классики, сверка протокола и сборка пакета с полными записями ПК
python packages/knp_forecast/src/train_m100_classics.py \
  --data data/m100_apr2022 \
  --output runs/m100_cpu_classics_bundle \
  --snn-cpu-dir runs/m100_cpu_altai \
  --snn-hybrid-dir runs/m100_cpu_hybrid_v2 \
  --pc-sources /path/to/01_reference_pc2_2026-12-07 /path/to/03_additional_2026-12-04_05
```
