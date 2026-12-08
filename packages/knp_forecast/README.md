# knp_forecast — обучение и пакетный инференс

| Точка входа | Назначение |
|---|---|
| `src/train_m100_cpu.py` | Обучение прогноза изменения средней температуры CPU на минуту вперёд по трём общим признакам: `T − T_base`, загрузка CPU и использование RAM |
| `src/train_m100_hybrid_v2.py` | Совместное обучение хостовой 1D-CNN v2, спайкового ядра AltAILIF и линейного декодера для той же задачи CPU |
| `src/train_m100_classics.py` | Обучение классических и последовательных моделей сравнения (`persistence`, `ridge`, `histgbdt`, `gru`, `lstm`, `transformer`) на том же CPU-протоколе и экспорт прогнозов в Parquet |
| `src/train_torch_altai.py` | Исходное обучение `pure_altai` и `hybrid_altai` v2 на многомерной телеметрии |
| `src/evaluate_forecaster.py` | Пакетный прогон и оценка моделей v2 в KNP, со сверкой спайков с NumPy |

Команды ниже выполняются из корня репозитория в окружении Python 3.14.

```bash
python -m pip install -r packages/knp_forecast/requirements.txt
```

Для гибридного обучения с экспортом ONNX установите также `onnx` и `onnxscript` либо передайте `--no-onnx`. Для инференса гибридной модели через ONNX установите `onnxruntime`; если ONNX-экспорта нет, понадобится PyTorch.

## M100, апрель 2022

```bash
python packages/knp_forecast/src/train_m100_cpu.py --data data/m100_apr2022 --output runs/m100_cpu_altai
```

В `--data` нужны `train.parquet` и `val.parquet` из [апрельской выборки](../../tools/m100_dataset/sample_composition.md). Можно указать любую локальную папку с этими файлами. Выходная папка должна быть новой. В неё сохраняются `altai_spec.npz`, конфиги кодировщика и декодера, веса декодера, порядок признаков и `T_base` по узлам, `val_metrics.json` и история обучения. С установленным KNP 2.0 и доступным CPU-бэкендом добавьте `--knp-backend /path/to/backend.so` для сверки с KNP после обучения.

Для гибридной v2 на той же выборке установите дополнительно `onnx` и `onnxruntime` и запустите:

```bash
python packages/knp_forecast/src/train_m100_hybrid_v2.py \
  --data data/m100_apr2022 --output runs/m100_cpu_hybrid_v2
```

Этот вариант использует окно телеметрии каждого узла и выбирает лучшую квантованную эпоху по RMSE на `val.parquet`. Экспорт содержит `hybrid_host.onnx` для CNN, `altai_spec.npz` для KNP, `hybrid_host_meta.npz` с весами декодера и `run.json` с параметрами подготовки окон. `--knp-backend /path/to/backend.so` добавляет сверку в KNP. Для повторной оценки без обучения передайте `--verify-run runs/m100_cpu_hybrid_v2` вместо `--output`. В отчёте сравнение спайкового ядра на одинаковых входных спайках отделено от сравнения двух реализаций CNN (ONNX Runtime и PyTorch). Этот экспорт используется [HTTP-сервисом](../../knp_inference/README.md).

### Классические и последовательные модели сравнения (`train_m100_classics.py`)

```bash
python packages/knp_forecast/src/train_m100_classics.py \
  --data data/m100_apr2022 \
  --output runs/m100_cpu_classics_bundle \
  --snn-cpu-dir runs/m100_cpu_altai \
  --snn-hybrid-dir runs/m100_cpu_hybrid_v2
```

Скрипт обучает `persistence`, `ridge`, `histgbdt_{mse,mae}`, `gru_{mse,mae}`, `lstm_{mse,mae}` и `transformer_{mse,mae}` строго на тех же 3 сигналах (`cpu_temp_c − T_base`, `cpu_util_pct`, `mem_used_pct`) и тех же минутных парах `ΔT_cpu`, оценивает `m100_cpu_altai` и `m100_cpu_hybrid_v2` на `val.parquet` и формирует пакет с прогнозами по `val`, `test_time`, `test_nodes` и ПК (дополнительные записи и калибровки ПК передаются через `--pc-sources` и `--pc-calibrations`). Подробная карточка и схема Parquet: [`docs/M100_CPU_CLASSICS_CARD.md`](docs/M100_CPU_CLASSICS_CARD.md), [`docs/PREDICTIONS_FORMAT.md`](docs/PREDICTIONS_FORMAT.md).

## Исходные модели v2

```bash
python packages/knp_forecast/src/train_torch_altai.py --arch pure_altai --data data/train_test_20-03 --output runs/pure_altai_v2
python packages/knp_forecast/src/train_torch_altai.py --arch hybrid_altai --data data/train_test_20-03 --output runs/hybrid_altai_v2 --no-onnx
```

Это **другой формат датасета**: `summary.json`, `{train,test}.parquet` и `{train,test}_targets.parquet`. Апрельские Parquet для CPU-эксперимента не подходят для этой команды.

Для инференса отдельно установите KNP 2.0 из wheel вашего дистрибутива и укажите путь к библиотеке CPU-бэкенда:

```bash
python packages/knp_forecast/src/evaluate_forecaster.py --run runs/pure_altai_v2 --data data/train_test_20-03 \
  --backend /path/to/backend.so --splits test --output runs/pure_altai_v2/eval_test
```

KNP, датасеты и сохранённые прогоны не входят в пакет. `evaluate_forecaster` работает с форматом данных v2; сверка нового CPU-экспорта выполняется отдельно, в `train_m100_cpu`.

Для онлайн-инференса CPU-модели используйте отдельный [HTTP-сервис KNP](../../knp_inference/README.md).

## Тесты

```bash
PYTHONPATH=packages/knp_forecast/src python -m unittest discover -s packages/knp_forecast/tests -v
```
