# knp_forecast — обучение, бенчмарки и пакетный инференс

| Точка входа | Назначение |
|---|---|
| `src/train_m100_cpu.py` | Обучение прогноза изменения средней температуры CPU на минуту вперёд по трём общим признакам: `T − T_base`, загрузка CPU и использование RAM |
| `src/m100_benchmark.py` | Бенчмарк архитектур `knp_forecast` (`pure_altai_m100`, `hybrid_altai_m100`, `hybrid_ann_m100`, `linear_16_{ols,l1}`, `gru/lstm/transformer`) на выборке M100 (апрель 2022) |
| `src/train_m100_classics.py` | Обучение классических и последовательных моделей сравнения T04 (`persistence`, `ridge`, `histgbdt`, `gru`, `lstm`, `transformer`) и экспорт прогнозов в едином формате Parquet |
| `src/train_torch_altai.py` | Исходное обучение `pure_altai` и `hybrid_altai` v2 на многомерной телеметрии (`20-03`) |
| `src/train_ablation_baselines.py` | Абляционные бейзлайны (`linear`, `ann_v1`, `ann_v2`, `seq`) на `data/train_test_20-03` |
| `src/evaluate_forecaster.py` | Пакетный прогон и оценка моделей v2 / не-SNN бейзлайнов в KNP, со сверкой спайков с NumPy |
| `src/compare_runs.py` | Сравнение оценённых запусков по группам метрик, аппаратному бюджету, пропускам и дрейфу |

Команды ниже выполняются из корня репозитория (Python 3.12+ / 3.14).

```bash
python -m pip install -r packages/knp_forecast/requirements.txt
```

Для гибридного обучения с экспортом ONNX установите также `onnx` и `onnxscript` либо передайте `--no-onnx`. Для инференса гибридной модели через ONNX установите `onnxruntime`; если ONNX-экспорта нет, понадобится PyTorch.

## M100, апрель 2022

### CPU-модель AltAI (`train_m100_cpu.py`)

```bash
python packages/knp_forecast/src/train_m100_cpu.py --data data/m100_apr2022 --output runs/m100_cpu_apr2022
```

В `--data` нужны `train.parquet` и `val.parquet` из [апрельской выборки](../../tools/m100_dataset/sample_composition.md). Можно указать любую локальную папку с этими файлами. Выходная папка должна быть новой. В неё сохраняются `altai_spec.npz`, конфиги кодировщика и декодера, веса декодера, порядок признаков и `T_base` по узлам, `val_metrics.json` и история обучения. С установленным KNP 2.0 и доступным CPU-бэкендом добавьте `--knp-backend /path/to/backend.so` для сверки с KNP после обучения.

### Бенчмарк SNN / гибридных / Seq-архитектур (`m100_benchmark.py`)

```bash
python packages/knp_forecast/src/m100_benchmark.py --data data/m100_apr2022 --output runs/m100_benchmark
```

Для побитовой сверки спайков с KNP 2.0 передайте `--knp-backend /path/to/libknp-cpu-single-threaded-backend.so` (или задайте `KNP_CPU_BACKEND`). Сводные результаты зафиксированы в [`docs/m100_benchmark_summary.md`](docs/m100_benchmark_summary.md).

### Классические модели сравнения T04 (`train_m100_classics.py`)

```bash
python packages/knp_forecast/src/train_m100_classics.py --data data/m100_apr2022 --output runs/t04_classics_bundle
```

По умолчанию скрипт использует записи ПК из монорепозитория (`data/demo/*.csv`, `packages/realtime_features/examples/*.csv`), агрегируя 1-секундные записи в 1-минутную сетку через [`unified_format/unified_format.py`](../../unified_format/unified_format.py); при необходимости дополнительные источники можно передать через `--pc-sources`. Карточка результатов и схема файлов прогнозов: [`docs/T04_classics_card.md`](docs/T04_classics_card.md), [`docs/PREDICTIONS_FORMAT.md`](docs/PREDICTIONS_FORMAT.md).

## Исходные модели v2

```bash
python packages/knp_forecast/src/train_torch_altai.py --arch pure_altai --data data/train_test_20-03 --output runs/pure_altai_v2
python packages/knp_forecast/src/train_torch_altai.py --arch hybrid_altai --data data/train_test_20-03 --output runs/hybrid_altai_v2 --no-onnx
```

Это **другой формат датасета**: `summary.json`, `{train,test}.parquet` и `{train,test}_targets.parquet`. Апрельские Parquet для M100 не подходят для этой команды.

Для инференса отдельно установите KNP 2.0 из wheel вашего дистрибутива и укажите путь к библиотеке CPU-бэкенда:

```bash
python packages/knp_forecast/src/evaluate_forecaster.py --run runs/pure_altai_v2 --data data/train_test_20-03 \
  --backend /path/to/backend.so --splits test --output runs/pure_altai_v2/eval_test
```

KNP, датасеты и сохранённые прогоны не входят в пакет. `evaluate_forecaster` работает с форматом данных v2; сверка нового CPU-экспорта выполняется отдельно, в `train_m100_cpu`.

## Тесты

```bash
PYTHONPATH=packages/knp_forecast/src python -m unittest discover -s packages/knp_forecast/tests -v
```
