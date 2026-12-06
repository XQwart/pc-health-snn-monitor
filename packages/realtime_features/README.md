# realtime_features - Потоковая подготовка минутных признаков телеметрии

Python-пакет без внешних зависимостей (только стандартная библиотека Python 3.10+), реализующий прослойку между секундным сборщиком датчиков (или воспроизведением CSV-записи) и моделью прогнозирования температуры на 1 минуту вперёд.

## Возможности

- Точная реализация правил Единого формата v1.0 (`unified_format.py`): выравнивание по минутам UTC (`:00`), порог полноты минуты `min_samples_per_min=30`, `mean` для 10 непрерывных датчиков, `sum` для `cpu_throttle_cnt`, побитовое `or` для `gpu_throttle_reasons`, `mode` для `stage`.
- Ограниченное заполнение пропусков вперёд (`fill_limit_min=3`) строго для 10 `mean`-полей; счётчик троттлинга CPU и битовая маска GPU никогда не протягиваются вперёд.
- Единый кодовый путь для живого режима и воспроизведения файлов: `process_csv()` и `iter_csv()` подают строки файла по одной в `push()`.
- Расчёт признаков для модели: отклонение от базовой нормы устройства (`cpu_temp_rel_c = cpu_temp_c - T_base`, опционально `gpu_temp_rel_c`), изменения температуры и загрузки за 1 и 5 минут (`cpu_temp_delta_1m/5m`, `cpu_util_delta_1m/5m`, `mem_used_delta_1m/5m`, а при наличии GPU также `gpu_temp_delta_1m/5m` и `gpu_util_delta_1m/5m`).
- Полная изоляция состояния по `device_id` и автоматический сброс истории при пропуске больше 3 минут, откате/перезапуске времени или явном вызове `reset_device()`.
- Безопасная работа на ПК без дискретной видеокарты (поля GPU остаются `None`, ядро признаков CPU+RAM заполняется полностью).
- Независимый пакетный эталон (`process_batch`, `compare_streaming_vs_batch`) для проверки точного совпадения потокового и файлового прогона.

## Использование в Python (бэкенд MVP)

```python
from realtime_features import DeviceBaseline, MinuteFeatureProcessor

proc = MinuteFeatureProcessor()

# Вариант 1: калибровка T_base из спокойной записи устройства
baseline = proc.fit_baseline_from_csv("examples/pc2_20261107_104939.csv")

# Вариант 2: ручная установка нормы
# proc.set_baseline("pc2", DeviceBaseline(cpu_temp_base_c=66.7, gpu_temp_base_c=49.3))

# Живой режим (по одному 1-секундному замеру в секунду)
emitted = proc.push({
    "timestamp": "2026-11-07T10:08:00Z",
    "device_id": "pc2",
    "source": "pc",
    "stage": "idle",
    "cpu_temp_c": 39.4,
    "cpu_temp_max_c": 43.0,
    "cpu_util_pct": 0.6,
    "mem_used_pct": 86.7,
})
for record in emitted:
    core_features = record.to_model_dict()           # 10 признаков CPU+RAM (работает и без GPU)
    full_payload = record.to_dict()                  # полный словарь для WebSocket / KNP / детектора
    unified_row = record.to_unified_row()            # 16 столбцов формата v1.0

# Воспроизведение CSV через тот же самый push()
records = proc.process_csv("examples/pc2_20261107_100734.csv")
```

## Командная строка (CLI)

```bash
# 1. Расчёт базовой нормы T_base по калибровочной записи
PYTHONPATH=src python3 -B -m realtime_features calibrate examples/pc2_20261107_104939.csv

# 2. Потоковое воспроизведение 1-секундного CSV в минутные признаки
PYTHONPATH=src python3 -B -m realtime_features replay examples/pc2_20261107_100734.csv \
  --calibration examples/pc2_20261107_104939.csv --format features-csv --out pc2_features.csv

# 3. Проверка точного совпадения потокового и пакетного прогона
PYTHONPATH=src python3 -B -m realtime_features parity examples/pc2_20261107_100734.csv \
  --calibration examples/pc2_20261107_104939.csv
```

## Запуск тестов

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```
