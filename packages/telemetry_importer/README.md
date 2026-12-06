# telemetry_importer - Конвейер импорта сторонних логов в Единый формат v1.0

Модульный расширяемый Python-пакет без внешних зависимостей (только стандартная библиотека Python 3.10+) для преобразования CSV-журналов сторонних программ мониторинга (Windows и Linux) в единый формат проекта (`unified_format.py` v1.0).

## Архитектура конвейера

```text
Исходный CSV
   -> [1. Decode & Sniff]      (UTF-8-SIG / UTF-8 / CP1251 / CP1252, разделитель , / ; / \t)
   -> [2. Adapter Registry]    (явный --source или --source auto)
   -> [3. Mapping Plan]        (сопоставление столбцов, явная защита от неоднозначностей)
   -> [4. Stream Parse]        (десятичные запятые, °F->°C, GHz->MHz, mW->W, локальное время -> UTC)
   -> [5. Align & Enrich]      (строгая монотонность UTC, опциональное слияние GPU-потока)
   -> [6. Sanitize & Validate] (выбросы и всплески > 1.5x лимита -> пустая ячейка, проверка обязательных полей)
   -> [7. Atomic Writer]       (<device_id>_<YYYYMMDD>_<HHMMSS>.csv + .meta.json + .report.json)
```

### Встроенные адаптеры
- `hwinfo` - HWiNFO64 CSV (Windows, EN/RU, CP1252/CP1251/UTF-8-SIG, завершающие строки заголовка и групп оборудования, выбор GPU)
- `aida64` - AIDA64 CSV (Windows, EN/RU, преамбула, строка секций и единиц, разрешение дублирующихся имён, единицы в ячейках)
- `glances` - Glances CSV (Linux/Windows/macOS, точные формулы M100 для CPU и памяти)
- `nvidia_smi` - NVIDIA-SMI CSV (Linux/Windows, самостоятельный режим или обогащение GPU)

## Использование из Python (для сервера MVP)

```python
from pathlib import Path
from telemetry_importer import PipelineConfig, convert_file

result = convert_file(
    Path("uploaded_log.csv"),
    PipelineConfig(
        source="auto",
        device_id="pc2",
        timezone="Asia/Yekaterinburg",
        out_dir=Path("imports"),
        gpu_power_limit_w=60.0,
    ),
)
print(result.csv_path, result.meta_path)
print(result.report.format_text())
```

## Использование из командной строки (CLI)

```bash
# Список адаптеров
PYTHONPATH=telemetry_importer/src python3 -m telemetry_importer list-adapters

# Инспекция файла без записи
PYTHONPATH=telemetry_importer/src python3 -m telemetry_importer inspect log.csv

# Конвертация (HWiNFO64 / AIDA64 / Glances / auto)
PYTHONPATH=telemetry_importer/src python3 -m telemetry_importer convert \
  telemetry_importer/examples/raw/hwinfo64_pc2_win.csv \
  --source auto --device-id pc2 --tz Asia/Yekaterinburg --out-dir out/
```

## Примеры логов и проверка

В папке `examples/raw/` собраны рабочие логи всех четырёх программ с тестового стенда `pc2` (Windows 11 + CachyOS Linux):
- `hwinfo64_pc2_win.csv` (HWiNFO64 8.16-5600, Windows 11, CP1252)
- `aida64_pc2_win.csv` (AIDA64 Extreme 7.40.7100, Windows 11, UTF-8-SIG)
- `glances_pc2_live.csv` (Glances 4.5.9, CachyOS Linux, UTF-8)
- `nvidia_smi_pc2_live.csv` (NVIDIA-SMI 620.73.04, CachyOS Linux, UTF-8)

Преобразованные результаты для всех сценариев (`hwinfo_win`, `aida64_win`, `glances_only`, `glances_plus_nvidia`, `nvidia_smi_only`) лежат в `examples/converted/` и проверены эталонным валидатором `unified_format.py check` без ошибок.

## Как добавить новый источник (масштабирование)

1. Создать файл `src/telemetry_importer/adapters/<my_tool>.py` с подклассом `BaseAdapter`.
2. Реализовать 3 метода: `probe(table)`, `build_plan(table, config)`, `iter_rows(table, plan, tz, config, stats)`.
3. Зарегистрировать класс в `adapters/__init__.py` (или через декоратор `@register_adapter`).

Ядро конвейера, CLI, валидация, санитизация и генерация `.meta.json` подхватят новый формат автоматически.

## Запуск автотестов

```bash
PYTHONPATH=telemetry_importer/src python3 -m unittest discover -s telemetry_importer/tests -v
```
