# Локальный сервер PC Health SNN Monitor

FastAPI-бэкенд обслуживает веб-интерфейс из каталога `frontend/`, REST API (`/api/v1/*`), WebSocket и SSE на одном адресе. Состояние сессии, буферы телеметрии и журнал инцидентов хранятся в памяти одного процесса, поэтому сервер запускается с одним воркером (`--workers 1`).

## Установка зависимостей

Файл `backend/requirements.txt` использует относительные editable-ссылки на локальные пакеты репозитория (`../packages/telemetry_importer`, `../packages/realtime_features`, `../tools/recording/linux_telemetry_inventory_v0.7.0`, `../unified_format`), поэтому установку выполняйте из каталога `backend/`.

На Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
cd backend
python -m pip install -r requirements.txt
cd ..
```

На Windows (PowerShell):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
Set-Location backend
python -m pip install -r requirements.txt
Set-Location ..
```

Для запуска тестов и линтера дополнительно установите dev-зависимости из `backend/`:

```bash
cd backend
python -m pip install -r requirements-dev.txt
cd ..
```

## Запуск

### 1. Запуск с сервисом инференса KNP (`knp-inference`)

Модель прогнозирования `snn-m100-apr2022-hybrid-v2` запускается отдельным контейнером из корневого `compose.yaml` и слушает `127.0.0.1:8001`:

```bash
cp .env.example .env
docker compose up -d knp-inference
```

После проверки готовности (`http://127.0.0.1:8001/health`) запустите бэкенд из корня репозитория:

```bash
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --workers 1
```

### 2. Автономный запуск без KNP (режим Persistence)

Бэкенд полностью работоспособен без запущенного `knp-inference`: при недоступности `:8001` маршрутизатор прогноза автоматически переключается на локальную модель `persistence` (`T(t+1) = T(t)`), фиксирует событие `knp_fallback` и периодически проверяет восстановление сервиса.

После запуска откройте:
- дашборд: `http://127.0.0.1:8000/`
- документацию OpenAPI: `http://127.0.0.1:8000/docs` и `http://127.0.0.1:8000/openapi.json`

## Быстрая демонстрация

1. Откройте `http://127.0.0.1:8000/` и выберите встроенную запись `rec_pc2_demo_20261207` (`data/demo/pc2_demo_20261207.csv`, 540 секунд с реальным эпизодом ухудшенного охлаждения `poor_cooling` и тепловым троттлингом CPU).
2. Выберите модель (`auto` при запущенном KNP или `persistence` офлайн), скорость воспроизведения (`0.5..120x`) и нажмите **Replay**.
3. Проверьте паузу, изменение скорости, продолжение, срабатывание и закрытие критического инцидента `crit_cpu_throttle`, а также выгрузку отчёта в JSON или CSV.

В каталоге записей по умолчанию сначала идёт `rec_pc2_demo_20261207` (с паспортом `.meta.json` и аппаратными порогами), затем вспомогательная длинная запись `rec_pc2_demo_20261107`. Дополнительные файлы Unified Format v1.0 (`step_s=1` или `step_s=60`) можно поместить в `backend/data/recordings/` до запуска или загрузить через `POST /api/v1/session/upload`.

## Обзор API (`/api/v1`)

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/api/v1/health` | Состояние сервера, доступность KNP, активная модель, `gpu_backend` (`nvml` / `amdgpu` / `none`) |
| `GET` | `/api/v1/system/info` | Метаданные хоста/устройства, аппаратные пороги, доступные поля, источники импорта и каталог записей |
| `GET` | `/api/v1/models` | Список моделей (`knp_snn`, `persistence`), их доступность, версия и активность |
| `GET` | `/api/v1/session/state` | Полный снимок текущей сессии, оценки состояния, калибровки, порогов и последнего прогноза |
| `POST` | `/api/v1/session/start-live` | Запуск живого мониторинга Linux-датчиков (`503` с `traceId`, если нет датчика температуры CPU) |
| `POST` | `/api/v1/session/start-replay` | Запуск воспроизведения каталожной записи (`speed`, `model`, `loop`, `calibration_file_id`) |
| `POST` | `/api/v1/session/upload` | Загрузка и конвертация Unified CSV (`step_s=1` / `60`) или логов HWiNFO / AIDA64 / Glances / `nvidia-smi` |
| `POST` | `/api/v1/session/pause` | Пауза активной сессии (`409`, если сессия не запущена) |
| `POST` | `/api/v1/session/resume` | Возобновление приостановленной сессии (`409`, если сессия не на паузе) |
| `POST` | `/api/v1/session/stop` | Остановка источника с сохранением истории, событий и отчёта |
| `POST` | `/api/v1/session/reset` | Остановка источника, очистка буферов, журнала, калибратора и сброс контекста KNP |
| `PATCH` | `/api/v1/session/speed` | Изменение скорости воспроизведения (`0.5..120.0`) для активного replay/upload |
| `GET` | `/api/v1/telemetry/history` | История телеметрии (`resolution=minute` / `second`, `limit`, UTC-фильтр `since`) |
| `GET` | `/api/v1/events` | Журнал инцидентов с фильтрацией (`severity`, `active_only`, `limit`, `offset`) |
| `GET` | `/api/v1/thresholds` | Текущие пороги перегрева, параметры калибровки и базовые температуры `t_base_*` |
| `PATCH` | `/api/v1/thresholds` | Изменение порогов на лету с проверкой `warn < crit` (`400`) и пересчётом коридора отклонений |
| `GET` | `/api/v1/reports/export` | Экспорт отчёта (`format=json` / `csv`, `include_telemetry=true` / `false`) в UTF-8 с `Content-Disposition` |
| `WS` | `/api/v1/ws/telemetry` | Поток `snapshot`, `tick`, `minute`, `event`, `status`, `error`; поддержка клиентского `ping` -> `pong` |
| `GET` | `/api/v1/stream/telemetry` | SSE-поток с именованными событиями `event: <type>`, начальным `snapshot` и `: keepalive` |

Неизвестные маршруты под `/api/*` для любых HTTP-методов возвращают JSON `404` (`{"detail": "..."}`).

## Детектор перегрева, калибровка и прогноз

- **Аппаратные критические правила (`critical`)**: `crit_cpu_temp`, `crit_cpu_throttle`, `crit_gpu_temp`, `crit_gpu_throttle` (поддерживаются режимы `gpu_rule=refined` и `gpu_rule=base`). Оценка выполняется строго по измеренным значениям: forward-filled минуты из `filled_fields` игнорируются.
- **Прогнозные предупреждения (`warning`)**: `dev_cpu` / `dev_gpu` при превышении порога отклонения в течение `consecutive_minutes` (по умолчанию 3) непрерывных UTC-минут подряд, а также `fc_cpu` / `fc_gpu` при превышении прогнозной температурой порога предупреждения.
- **Калибровка `3*sigma`**: по спокойным непрерывным минутным парам (`not_started` -> `calibrating` -> `calibrated` при 5 парах) вычисляется `sigma_cpu_c`, порог отклонения `deviation_cpu_c` и доверительный коридор прогноза (`lower_bound_c`, `upper_bound_c`), а также генерируется событие `calibration_completed`.
- **Интеграция с KNP**: запросы `POST /predict` отправляют UTC-метку, санитизированные признаки и флаг `history_reset`; при `409 Conflict` выполняется автоматический повтор с `history_reset=true`; при `loop=true` и `reset` отправляется `POST /reset`. Отсутствующая `cpu_temp_c` пропускает удалённый вызов без активации cooldown.

## Переменные окружения

Скопируйте `backend/.env.example` в `backend/.env` для локальной настройки:

| Переменная | По умолчанию | Описание |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | Хост приложения |
| `APP_PORT` | `8000` | Порт приложения |
| `LOG_LEVEL` | `INFO` | Уровень логирования (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `KNP_BASE_URL` | `http://127.0.0.1:8001` | Базовый URL сервиса `knp-inference` (поддерживается алиас `KNP_SERVICE_URL`) |
| `KNP_TIMEOUT_S` | `2.0` | Таймаут HTTP-запросов к KNP в секундах |
| `KNP_RETRY_COOLDOWN_S` | `10.0` | Пауза перед повторной проверкой KNP после перехода в fallback |
| `MAX_UPLOAD_BYTES` | `52428800` | Максимальный размер загружаемых файлов в одном запросе (50 МиБ) |
| `DEFAULT_TIMEZONE` | `Asia/Yekaterinburg` | Часовой пояс по умолчанию для импорта логов и хоста |
| `SERVE_FRONTEND` | `true` | Отдача статического интерфейса из `frontend/` на `/` |
| `WS_QUEUE_MAXSIZE` | `256` | Размер очереди сообщений на каждого подписчика WebSocket/SSE |
| `SSE_KEEPALIVE_S` | `15.0` | Интервал отправки комментария `: keepalive` в SSE |
| `CORS_ORIGINS` | `http://localhost:8080,http://127.0.0.1:8080` | Дополнительные разрешённые CORS-источники (локальные `localhost` / `127.0.0.1` разрешены автоматически) |

## Тестирование и проверка качества

Запуск всех наборов тестов из корня репозитория:

```bash
python -m pytest -v backend/tests
python -m pytest -q packages/realtime_features/tests
python -m pytest -q packages/telemetry_importer/tests
python -m pytest -q tools/recording/linux_telemetry_inventory_v0.7.0
```

Проверка статическим анализатором `ruff`:

```bash
ruff check --select E,F,W,I,UP,B,SIM,C90,FURB,PLR0912,PLR0913,PLR0915 --config lint.mccabe.max-complexity=8 backend
```

Для сквозной браузерной проверки (требуются Chrome и Playwright; датчики и KNP подменяются тестовыми реализациями):

```bash
cd backend
python -m tests.browser_replay
```

Актуальные примеры ответов API, снятые на реальной записи `rec_pc2_demo_20261207`, находятся в [examples](examples/):
- [health.json](examples/health.json) - ответ `GET /api/v1/health`
- [session.json](examples/session.json) - ответ `GET /api/v1/session/state` после завершения replay
- [minute.json](examples/minute.json) - потоковый конверт `minute` в момент перегрева (`crit_cpu_throttle`)
- [event.test.json](examples/event.test.json) - потоковый конверт `event` при закрытии инцидента
- [report.json](examples/report.json) - экспорт `GET /api/v1/reports/export?format=json&include_telemetry=true`

## Проверка живых датчиков на Linux

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/session/start-live \
  -H 'Content-Type: application/json' \
  -d '{"device_id":"pc1","gpu_backend":"none","model":"persistence"}'
sleep 3
curl -s http://127.0.0.1:8000/api/v1/session/state
curl -s 'http://127.0.0.1:8000/api/v1/telemetry/history?resolution=second&limit=5'
curl -s -X POST http://127.0.0.1:8000/api/v1/session/stop
```

Для мониторинга NVIDIA GPU установите драйвер NVIDIA и Python-биндинг NVML из [requirements-nvidia.txt](../tools/recording/linux_telemetry_inventory_v0.7.0/requirements-nvidia.txt), затем передайте `"gpu_backend": "auto"` или `"nvidia"`.
