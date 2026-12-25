# knp_forecast — обучение и пакетный инференс

| Точка входа | Назначение |
|---|---|
| `src/train_m100_cpu.py` | Обучение прогноза изменения средней температуры CPU на минуту вперёд по трём общим признакам: `T − T_base`, загрузка CPU и использование RAM |
| `src/train_m100_hybrid_v2.py` | Совместное обучение хостовой 1D-CNN v2, спайкового ядра AltAILIF и линейного декодера для той же задачи CPU |
| `src/train_torch_altai.py` | Исходное обучение `pure_altai` и `hybrid_altai` v2 на многомерной телеметрии |
| `src/evaluate_forecaster.py` | Пакетный прогон и оценка моделей v2 в KNP, со сверкой спайков с NumPy |

Команды ниже выполняются из корня репозитория в окружении Python 3.14.

```bash
python -m pip install -r packages/knp_forecast/requirements.txt
```

Для гибридного обучения с экспортом ONNX установите также `onnx` и `onnxscript` либо передайте `--no-onnx`. Для инференса гибридной модели через ONNX установите `onnxruntime`; если ONNX-экспорта нет, понадобится PyTorch.

## M100, апрель 2022

```bash
python packages/knp_forecast/src/train_m100_cpu.py --data data/m100_apr2022 --output runs/m100_cpu_apr2022
```

В `--data` нужны `train.parquet` и `val.parquet` из [апрельской выборки](../../tools/m100_dataset/sample_composition.md). Можно указать любую локальную папку с этими файлами. Выходная папка должна быть новой. В неё сохраняются `altai_spec.npz`, конфиги кодировщика и декодера, веса декодера, порядок признаков и `T_base` по узлам, `val_metrics.json` и история обучения. С установленным KNP 2.0 и доступным CPU-бэкендом добавьте `--knp-backend /path/to/backend.so` для сверки с KNP после обучения.

Для гибридной v2 на той же выборке установите дополнительно `onnx` и `onnxruntime` и запустите:

```bash
python packages/knp_forecast/src/train_m100_hybrid_v2.py \
  --data data/m100_apr2022 --output runs/m100_cpu_hybrid_v2
```

Этот вариант использует окно телеметрии каждого узла и выбирает лучшую квантованную эпоху по RMSE на `val.parquet`. Экспорт содержит `hybrid_host.onnx` для CNN, `altai_spec.npz` для KNP, `hybrid_host_meta.npz` с весами декодера и `run.json` с параметрами подготовки окон. `--knp-backend /path/to/backend.so` добавляет сверку в KNP. Для повторной оценки без обучения передайте `--verify-run runs/m100_cpu_hybrid_v2` вместо `--output`. В отчёте сравнение спайкового ядра на одинаковых входных спайках отделено от сравнения двух реализаций CNN (ONNX Runtime и PyTorch). Этот экспорт используется [HTTP-сервисом](../../knp_inference/README.md).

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

## Нативное обучение классификатора силы нагрева в KNP CPU

План и ограничения: [docs/knp_native_classifier_training_plan.md](../../docs/knp_native_classifier_training_plan.md).
Отчёт по этапам 0–5: [docs/knp_native_classifier_report.md](../../docs/knp_native_classifier_report.md).

Пластичные веса `memory -> class_head` изменяются внутри KNP CPU backend. Хостовый Python готовит события, выбирает целочисленные пороги головы на `fit/cal` и считает метрики; C++ helper только создаёт/загружает сеть KNP, подаёт спайки и читает состояние через KNP API. Сборка helper и описание режимов: [native/README.md](native/README.md).

```bash
packages/knp_forecast/native/build.sh

# Этап 0: минимальная проверка пластичности KNP
.venv-knp/bin/python packages/knp_forecast/src/run_native_stage0.py \
  --output runs/knp_native_stage0

# Этап 1: бинарный порог delta_cpu_temp >= 3 C
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 1 --output runs/knp_native_classifier_stage1 --epochs 5

# Этап 2: четыре ordinal-бита 0.5/1.5/3/6 C
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2 --epochs 5

# Альтернативная фиксированная память из Revised Carry export
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2_revised_memory \
  --epochs 5 --memory-source revised_carry

# Прямая пластичная ветка input -> class_head (176 линий на выход, fan-in 512)
# По умолчанию при выборе порогов действует штраф за invalid ordinal-коды.
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2_direct_skip \
  --epochs 5 --skip-fanin 176 --invalid-code-penalty 1.0

# Фиксированный скрытый reservoir-слой (64 нейрона)
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2_hidden64 \
  --epochs 5 --hidden-neurons 64 --hidden-fanin 8 --hidden-threshold 2

# Обучаемый hidden-слой: staged-обучение (hidden phase -> frozen head phase)
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2_hidden_trainable \
  --epochs 5 --hidden-neurons 64 --hidden-fanin 32 --hidden-threshold 1 \
  --hidden-trainable --hidden-epochs 3

# Пост-тренировочная квантизация и экспорт под AltAI-2
.venv-knp/bin/python packages/knp_forecast/src/export_native_altai.py \
  --run runs/knp_native_classifier_stage2
```

Каждый прогон сохраняет `run.json`, `target_definition.json`, `encoder.json`,
`class_counts.json`, `teacher_config.json`, `knp_initial_weights.npz`,
`knp_final_weights.npz`, `weight_history.npz`, `train/cal/val_metrics.json`,
`knp_training_log.jsonl`, `reset_check.json`, `hardware_audit.json`,
`verification.json`, `stage3_memory_assessment.json` и `hidden_source.json`.
После отдельной пост-тренировочной квантизации (`export_native_altai.py`)
создаются `altai_spec.npz`, `altai_spec_audit.json`,
`quantization_report.json`, `quantized_metrics.json` и
`quantized_verification.json`. Нативные float-веса KNP CPU остаются
CPU-прототипом; аппаратный аудит проходит именно квантизованный экспорт.

## Тесты

```bash
PYTHONPATH=packages/knp_forecast/src python -m unittest discover -s packages/knp_forecast/tests -v
```
