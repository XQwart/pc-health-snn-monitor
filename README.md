# PC Health SNN Monitor (UrFU x Kaspersky Lab)

**[Итоги KNP по нагреву CPU, данные и 42 отчёта](docs/knp_results.md)** · [Рейтинг 19 моделей](runs/temporal_cv19/report.md)

Лидер временной кросс-валидации — Soft WTA с совместным подбором Heating и Strong, Macro-F1 **0,3896 ± 0,0081** на трёх фолдах и трёх seed. Независимый апрельский тест закрыт.

[Joint Gain на трёх признаках M100](runs/m100_three_joint/report.md) · [Граф KNP и параметры](runs/m100_three_joint/)

[История ранних экспериментов KNP](docs/knp_handoff.md) · [Сводная таблица и проверка на 10 инициализациях](runs/specialist_seeds_full/report.md)

[Классификаторы KNP и повтор экспериментов](docs/homeostatic_global_wta.md) · [Итоговое сравнение Homeostatic Competitive Hidden + Global WTA](runs/homeostatic256_full/report.md)

Локальная автономная MVP-система мониторинга аппаратного состояния ПК и минутного прогнозирования перегрева CPU на базе спайковой нейронной сети (Kaspersky Neuromorphic Platform, KNP) и классических моделей сравнения. Система работает полностью офлайн (без доступа к интернету и без сторонних сборщиков): интерфейс отдаётся напрямую локальным сервером FastAPI (`StaticFiles`) или любым встроенным HTTP-сервером Python.

## Структура репозитория

| Путь | Назначение |
| --- | --- |
| [`unified_format/unified_format.py`](unified_format/unified_format.py) | Единый формат телеметрии v1.0, валидация (`check`) и агрегация секундных записей в минутные (`to_minute`) |
| [`packages/telemetry_importer/`](packages/telemetry_importer/) | Конвертер логов сторонних программ (HWiNFO64, AIDA64, Glances, nvidia-smi) в единый формат v1.0, документация форматов, реальные примеры логов и автотесты |
| [`packages/realtime_features/`](packages/realtime_features/) | Потоковая подготовка минутных признаков телеметрии: агрегация секундных замеров в минутные по правилам формата v1.0, калибровка базовой нормы `T_base`, расчёт относительной температуры и изменений за 1 и 5 минут, обработка пропусков и сбросов, CLI и автотесты |
| [`packages/knp_forecast/`](packages/knp_forecast/) | Обучение CPU-модели на выборке M100 за апрель 2022, исходные модели AltAI v2 и пакетный инференс в KNP |
| [`tools/m100_dataset/`](tools/m100_dataset/) | Скрипт сборки выборки Marconi100 (апрель 2022) под общие признаки с ПК (`build_m100_unified.py`) и описание её состава (`sample_composition.md`) |
| [`tools/recording/`](tools/recording/) | Сборщик телеметрии Linux (`linux_telemetry_inventory_v0.7.0`) и сценарии нагрузочных экспериментов (`task4_recording`) |
| [`data/demo/`](data/demo/) | Лёгкая 9-минутная демо-запись телеметрии (`pc2_demo_20261207.csv` + `.meta.json`, ~46 КБ) для офлайн-воспроизведения (`POST /api/v1/session/start-replay`) и показа UI; ссылка на полный пакет из 13 записей в [`data/README.md`](data/README.md) |
| [`frontend/`](frontend/) | Статический офлайн веб-экран мониторинга (HTML + CSS + Vanilla ES Modules JS) с графиком температуры, журналом событий, демо-режимом, поддержкой ПК без GPU и клиентом FastAPI REST + WebSocket/SSE |
| [`knp_inference/`](knp_inference/) | Отдельный HTTP-сервис минутного прогноза температуры CPU в KNP |
| [`docs/backend_architecture.md`](docs/backend_architecture.md) | Архитектура локального Python-сервера MVP (FastAPI + `StaticFiles`): структура модулей, контракт REST + WebSocket/SSE маршрутов, интеграция датчиков Linux, конвертера логов, модуля минутных признаков, KNP-сервиса прогноза, модуля определения перегрева и 4 UML-диаграммы (Mermaid) |

## Быстрый старт по модулям

### Конвертер сторонних логов (`packages/telemetry_importer`)

```bash
cd packages/telemetry_importer
PYTHONPATH=src:../../unified_format python3 -B -m unittest discover -s tests -v
```

Подробнее: [`packages/telemetry_importer/README.md`](packages/telemetry_importer/README.md).

### Модуль потоковых минутных признаков (`packages/realtime_features`)

```bash
cd packages/realtime_features
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

Проверка совпадения потокового и пакетного расчёта на реальной записи `pc2`:

```bash
cd packages/realtime_features
PYTHONPATH=src python3 -B -m realtime_features parity examples/pc2_20261107_100734.csv \
  --calibration examples/pc2_20261107_104939.csv
```

Подробнее: [`packages/realtime_features/README.md`](packages/realtime_features/README.md).

### Веб-экран мониторинга (`frontend`)

В рабочем режиме статические файлы из `frontend/` отдаёт локальный FastAPI-сервер на `http://127.0.0.1:8000/` (через `StaticFiles`). Для автономного предпросмотра без запуска бэкенда достаточно одного Python:

```bash
python3 -m http.server 8080 --directory frontend
```

Откройте `http://127.0.0.1:8080/` в браузере. Если локальный FastAPI-сервер не запущен, интерфейс автоматически переходит в офлайн демо-режим с переключением сценариев (`Норма`, `Предупреждение`, `Критическое`) и режимом ПК без GPU. Подробнее: [`frontend/README.md`](frontend/README.md).

### Архитектура бэкенда (`docs/backend_architecture.md`)

Полная спецификация локального FastAPI-сервера MVP (`http://127.0.0.1:8000`, префикс `/api/v1` + раздача `frontend/` на `/`), Pydantic v2 DTO, потоковых событий WebSocket/SSE, интеграции датчиков Linux и KNP-сервиса прогноза (`http://127.0.0.1:8001`), а также пошаговый план реализации находятся в [`docs/backend_architecture.md`](docs/backend_architecture.md).

KNP-сервис CPU-прогноза запускается из корневого [`compose.yaml`](compose.yaml). Куда положить экспорт и как проверить запросы — в [README сервиса](knp_inference/README.md).

## Правила репозитория

Крупные датасеты (`*.parquet`), архивы (`*.zip`, `*.7z`), бинарные отчёты (`*.docx`), кэши Python (`__pycache__/`, `*.pyc`) и файлы окружения (`.env`) исключены из Git через [`.gitignore`](.gitignore).
