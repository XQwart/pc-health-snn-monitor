# Архитектура локального Python-сервера MVP (FastAPI)

**Проект:** Система анализа состояния оборудования ИТ-системы на базе нейроморфных технологий (УрФУ x Лаборатория Касперского)  
**Итерация:** Итерация 2 - Разработка MVP  
**Целевой модуль:** Локальный Python-сервер MVP с чтением датчиков, воспроизведением файлов и раздачей веб-интерфейса (исполнитель: Воронин Н. Ю.)  
**Интегрируемые модули:** конвертер сторонних программ (`telemetry_importer`), модуль минутных признаков (`realtime_features`), сборщик датчиков Linux (`linux_record.py` v0.7.0), KNP-сервис прогноза (`127.0.0.1:8001`), модуль определения перегрева и журнала событий, статический веб-экран мониторинга (`frontend/`)

---

## Содержание

1. [Архитектурные принципы и соглашения FastAPI-сервера](#1-архитектурные-принципы-и-соглашения-fastapi-сервера)
2. [Целевая структура директорий и раздача веб-интерфейса](#2-целевая-структура-директорий-и-раздача-веб-интерфейса)
3. [Полная спецификация REST API, WebSocket и SSE](#3-полная-спецификация-rest-api-websocket-и-sse)
4. [Внутренние интеграции и конвейер обработки данных](#4-внутренние-интеграции-и-конвейер-обработки-данных)
5. [UML-диаграммы архитектуры и поведения (Mermaid)](#5-uml-диаграммы-архитектуры-и-поведения-mermaid)
6. [Пошаговое руководство по реализации и тестированию для Николая](#6-пошаговое-руководство-по-реализации-и-тестированию-для-николая)

---

## 1. Архитектурные принципы и соглашения FastAPI-сервера

Локальный сервер MVP проектируется как автономное однопроцессное Python-приложение на базе **FastAPI** и **uvicorn**, работающее полностью офлайн на машине пользователя (`http://127.0.0.1:8000`). Единый сервер одновременно обслуживает:

- **REST API и потоки реального времени** (`/api/v1/*`, WebSocket `/api/v1/ws/telemetry`, резервный SSE `/api/v1/stream/telemetry`);
- **статический веб-интерфейс дашборда** (`frontend/`: чистые HTML5, CSS3 и нативные ES-модули JavaScript), раздаваемый напрямую через `FastAPI` / `StaticFiles` на корневом пути `/`.

Пользователь запускает систему одной командой Python (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) и открывает `http://127.0.0.1:8000/` в любом современном браузере. Доступ в интернет, сторонние среды выполнения и предварительная сборка интерфейса не требуются.

### 1.1 Матрица архитектурных слоев и соглашений (`backend/`)

| Слой / механизм | Расположение в `backend/` | Принципы и соглашения реализации |
|---|---|---|
| Точка входа и фабрика приложения | `app/main.py` | Фабрика `create_app() -> FastAPI` и модульный экземпляр `app = create_app()` для запуска `uvicorn app.main:app --host 127.0.0.1 --port 8000`. Подключает `init_exception_handlers`, `LogRequestsMiddleware`, опциональный локальный `CORSMiddleware`, роутеры `/api/v1` и в самом конце `StaticFiles` на `/`. |
| Раздача статического веб-интерфейса | `app/main.py` (`StaticFiles`) | Монтирование `app.mount("/", StaticFiles(directory=str(config.frontend_dir), html=True), name="frontend")` выполняется строго после регистрации всех REST-маршрутов `/api/v1/*`, WebSocket `/api/v1/ws/telemetry` и SSE `/api/v1/stream/telemetry`, чтобы обработчик статики никогда не перехватывал API и WebSocket. |
| Управление жизненным циклом | `app/core/lifespan.py` | Контекстный менеджер `@asynccontextmanager async def lifespan(app: FastAPI)` настраивает логирование, создает `httpx.AsyncClient` для KNP (`127.0.0.1:8001`), инициализирует репозитории, `StreamBroadcaster`, `KnpInferenceClient`, `AlertService` и `SessionManager`, сохраняет их в `app.state.*`, а в блоке `finally:` корректно останавливает сессию, закрывает `Probe` и `httpx.AsyncClient`. |
| Конфигурация | `app/core/config.py` | Класс `Config(BaseSettings)` с `SettingsConfigDict(env_file=".env", extra="ignore")` и кэшируемой фабрикой `@lru_cache def get_config()`. Параметры: `HOST`, `PORT`, `SERVE_FRONTEND`, `FRONTEND_DIR`, `CORS_ORIGINS`, `KNP_BASE_URL`, `KNP_TIMEOUT_S`, `DATA_DIR`, `UPLOADS_DIR`, `MAX_UPLOAD_BYTES`, `DEFAULT_TIMEZONE`, `LOG_LEVEL`. |
| Константы путей и домена | `app/core/constants.py` | Вычисляемые пути `BASE_DIR = Path(__file__).resolve().parents[2]`, `REPO_ROOT = BASE_DIR.parent`, `FRONTEND_DIR = REPO_ROOT / "frontend"`, `DATA_DIR`, `RECORDINGS_DIR`, `UPLOADS_DIR`, значения по умолчанию из `unified_format.py` v1.0 и `metrics.py` v1.2. |
| Логирование | `app/core/logger.py` | Функция `setup_logging(level)` с единым форматом `%(asctime)s \| %(levelname)-8s \| %(name)s \| %(message)s`, выводом в stdout и файл `backend/logs/app.log`, а также понижением шума логгеров `httpx`, `httpcore` и `uvicorn.access`. |
| HTTP-клиент для KNP | `app/core/http.py` | Фабрика `create_knp_http_client(config) -> httpx.AsyncClient` с жестким таймаутом `knp_timeout_s` и пулом соединений; внедряется в сервисы через `request.app.state.knp_http_client` (`KnpHttpClientDep`). |
| Внедрение зависимостей (DI) | `app/dependencies/{config,http,repositories,services}.py` | Типизированные псевдонимы `Annotated[T, Depends(get_...)]` (`ConfigDep`, `KnpHttpClientDep`, `TelemetryRepoDep`, `EventRepoDep`, `RecordingRepoDep`, `SessionManagerDep`, `ImportServiceDep`, `ReportServiceDep`, `SystemServiceDep`). |
| Роутинг | `app/routes/__init__.py` и `app/routes/*_routes.py` | Корневой `APIRouter(prefix="/api/v1")` объединяет доменные модули (`health_routes`, `session_routes`, `telemetry_routes`, `events_routes`, `thresholds_routes`, `reports_routes`, `stream_routes`). Хендлеры тонкие, с явным `status_code=status.HTTP_...` и типизированным возвратом. |
| Схемы Pydantic v2 | `app/schemas/*_schemas.py` и `stream_events.py` | Модели `BaseModel` v2 с `ConfigDict(from_attributes=True)`, `Field(...)`, `Literal`, ключами в `snake_case` (единый словарь с `unified_format.py` и `realtime_features`), строгой типизацией `float \| None` (без `NaN`), отдельным `StreamEventType(str, Enum)` для потоковых событий. |
| Слои сервисов и репозиториев | `app/services/*`, `app/repositories/*` | Разделение бизнес-логики (`SessionManager`, источники, конвейер признаков, маршрутизатор прогноза, детектор перегрева, импорт, отчеты) и хранилищ (`TelemetryRepository`, `EventRepository`, `RecordingRepository`). Зависимости передаются через `__init__`, а импорты только для типов оформляются под `if TYPE_CHECKING:`. |
| Единая обработка ошибок | `app/exceptions/base_exceptions.py`, `handlers.py` | Иерархия `AppError`: `BadRequestError(400)`, `NotFoundError(404)`, `ConflictError(409)`, `UnprocessableEntityError(422)`, `ExternalServiceError(502)`, `ServiceUnavailableError(503)`. Регистрация через `init_exception_handlers(app)`: `{"detail": ...}` для 4xx и `{"detail": ..., "traceId": ...}` для 5xx. |
| Middleware и потоковая отдача | `app/middlewares/logging_middleware.py`, `stream_routes.py` | `LogRequestsMiddleware` логирует метод, путь, код ответа и длительность HTTP-запросов в мс. Основной поток телеметрии идет по WebSocket `/api/v1/ws/telemetry`, резервный SSE `/api/v1/stream/telemetry` использует `StreamingResponse` с заголовками `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, `Connection: keep-alive`. |
| Тестирование | `backend/pytest.ini`, `backend/tests/conftest.py` | `pytest.ini` (`testpaths = tests`, `asyncio_mode = auto`), `conftest.py` добавляет `BACKEND_ROOT` в `sys.path` и предоставляет фикстуры `FakeProbe`, `MockKnpTransport`, `AsyncClient(transport=ASGITransport(app=app))`. |

### 1.2 Принципы локального автономного развертывания MVP

Сервер работает локально на хосте пользователя (`127.0.0.1:8000`) и оптимизирован под надежную офлайн-эксплуатацию:

- **100% офлайн без внешних зависимостей:** веб-интерфейс состоит из статических файлов `frontend/index.html`, `frontend/styles/*.css`, `frontend/js/**/*.js`, `frontend/assets/logo.svg` без внешних CDN-ссылок, без шага сборки и без дополнительных сред выполнения. Единственный рантайм на хосте - Python 3 (и опциональный локальный Docker-контейнер KNP на `127.0.0.1:8001`).
- **Единый origin (Same-Origin):** так как FastAPI отдает статику фронтенда с `/` и API с `/api/v1/*` на одном адресе `http://127.0.0.1:8000`, браузерный клиент использует относительные пути `/api/v1/...` и автоматически вычисляет адрес WebSocket из `window.location.host` (`ws://127.0.0.1:8000/api/v1/ws/telemetry`). Предварительные CORS-запросы не требуются.
- **Легкое хранение данных без внешних СУБД:** оперативные данные активной сессии живут в быстрых in-memory структурах (`collections.deque` и словарях под `asyncio.Lock`), а записи телеметрии и загруженные логи хранятся на локальном диске в `backend/data/`.
- **Строго один процесс `uvicorn` (`--workers 1`):** состояние сессии, открытый экземпляр `Probe` (NVML/amdgpu/sysfs), кольцевые буферы истории и подключенные WebSocket-клиенты находятся в памяти одного процесса Python.
- **Локальная безопасность по умолчанию:** сервер привязывается к loopback-интерфейсу `127.0.0.1` и не открывается во внешнюю сеть.

---

## 2. Целевая структура директорий и раздача веб-интерфейса

Бэкенд располагается в каталоге `pc-health-snn-monitor/backend/` и напрямую подключает готовые модули монорепозитория без дублирования кода:

- `packages/telemetry_importer/` - конвертер логов сторонних программ (HWiNFO64, AIDA64, Glances, NVIDIA-SMI) в единый формат v1.0;
- `packages/realtime_features/` - потоковая агрегация 1 с -> 1 мин и расчет минутных признаков (`MinuteFeatureProcessor`);
- `tools/recording/linux_telemetry_inventory_v0.7.0/` - сборщик датчиков Linux (`linux_record.py`, классы `Probe`, `Gpu`, `AmdGpu` для NVIDIA/AMD/CPU-only);
- `unified_format/unified_format.py` - спецификация и валидатор `check_rows()` единого формата v1.0;
- `frontend/` - статический автономный веб-интерфейс дашборда (HTML5 + CSS3 + нативные ES-модули JS), монтируемый FastAPI через `StaticFiles`.

```text
pc-health-snn-monitor/
├── unified_format/
│   └── unified_format.py                      # Спецификация и check_rows() единого формата v1.0
├── packages/
│   ├── telemetry_importer/                    # Конвертер сторонних логов (pip install -e)
│   └── realtime_features/                     # Модуль минутных признаков (pip install -e)
├── tools/
│   ├── m100_dataset/                          # Инструменты подготовки выборки Marconi100
│   └── recording/
│       └── linux_telemetry_inventory_v0.7.0/  # Сборщик датчиков Linux (Probe, Gpu, AmdGpu)
├── docs/
│   └── backend_architecture.md                # Данный архитектурный документ
├── frontend/                                  # Статический офлайн веб-интерфейс (раздается FastAPI StaticFiles)
│   ├── index.html                             # Точка входа HTML5, SVG-спрайт, инициализация темы, <script type="module">
│   ├── README.md                              # Инструкция запуска через FastAPI и python3 -m http.server
│   ├── assets/
│   │   └── logo.svg                           # Векторный логотип и иконка вкладки браузера
│   ├── styles/
│   │   ├── tokens.css                         # Токены светлой/темной тем и статусов состояния
│   │   ├── global.css                         # Базовая верстка, верхняя панель, управление, журнал, модалка
│   │   └── dashboard.css                      # Панель «Статистика», спарклайны, SVG-график, сетка 11 признаков
│   └── js/
│       ├── main.js                            # Точка входа ES-модулей: инициализация хранилища и компонентов
│       ├── config.js                          # Относительные URL /api/v1/* и ws://<host>/api/v1/ws/telemetry + ?api=
│       ├── api/
│       │   ├── client.js                      # Fetch-клиент всех REST-маршрутов /api/v1/* и экспорта отчетов
│       │   ├── stream.js                      # WebSocket /api/v1/ws/telemetry + ping/backoff + SSE fallback
│       │   └── mappers.js                     # Null-safe маппер snake_case API DTO -> модель UI (включая ПК без GPU)
│       ├── state/
│       │   └── store.js                       # Реактивное pub-sub хранилище сессии, телеметрии, событий, темы и демо
│       ├── components/
│       │   ├── topbar.js                      # Верхняя панель: статус сервера/потока/модели, пороги, экспорт, тема
│       │   ├── controls.js                    # Управление Live/Replay/Upload/Pause/Stop/Reset/Speed/Model и демо
│       │   ├── banner.js                      # Баннер состояния оборудования (Норма/Предупреждение/Критическое)
│       │   ├── rail.js                        # Левая панель «Статистика»: плитки CPU, Память, GPU со спарклайнами
│       │   ├── chart.js                       # Интерактивный SVG-график (15/30 мин, +1 мин прогноз, коридор, тултипы)
│       │   ├── metrics.js                     # Сетка 11 общих признаков телеметрии (null-safe '-')
│       │   ├── events.js                      # Журнал событий перегрева с фильтром по важности
│       │   └── thresholdsModal.js             # Модальное окно просмотра и изменения порогов (GET/PATCH /thresholds)
│       └── utils/
│           ├── format.js                      # Безопасное форматирование чисел и дат в ru-RU (без NaN)
│           ├── features.js                    # Описание 11 общих признаков и детекция наличия GPU
│           ├── state.js                       # Локальная оценка состояния для автономного демо-режима
│           ├── demoData.js                    # Детерминированные офлайн-сценарии (Норма/Предупреждение/Критическое + Без GPU)
│           └── export.js                      # Экспорт JSON/CSV в демо-режиме и загрузка Blob-отчетов от сервера
└── backend/
    ├── .env.example                           # Шаблон локальных переменных окружения
    ├── pytest.ini                             # Конфигурация pytest (testpaths=tests, asyncio_mode=auto)
    ├── requirements.txt                       # Зависимости сервера (fastapi, uvicorn, httpx, psutil, ...)
    ├── requirements-dev.txt                   # Зависимости тестов (pytest, pytest-asyncio, ruff)
    ├── README.md                              # Инструкция установки и запуска
    ├── data/
    │   ├── recordings/                        # Готовые CSV + .meta.json для режима Replay и демонстрации
    │   └── uploads/                           # Загруженные и сконвертированные через telemetry_importer логи
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                            # create_app() + app = create_app(), роутеры /api/v1, StaticFiles на /
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── config.py                      # Config(BaseSettings) + @lru_cache get_config() (включая FRONTEND_DIR)
    │   │   ├── constants.py                   # Пути BASE_DIR/REPO_ROOT/FRONTEND_DIR/DATA_DIR, дефолты порогов
    │   │   ├── http.py                        # Фабрика create_knp_http_client(config) -> httpx.AsyncClient
    │   │   ├── lifespan.py                    # Инициализация app.state.* при старте и graceful shutdown
    │   │   └── logger.py                      # setup_logging() -> консоль + backend/logs/app.log
    │   ├── dependencies/
    │   │   ├── __init__.py
    │   │   ├── config.py                      # ConfigDep = Annotated[Config, Depends(get_config)]
    │   │   ├── http.py                        # KnpHttpClientDep из request.app.state
    │   │   ├── repositories.py                # TelemetryRepoDep, EventRepoDep, RecordingRepoDep
    │   │   └── services.py                    # SessionManagerDep, SystemServiceDep, ImportServiceDep, ...
    │   ├── exceptions/
    │   │   ├── __init__.py
    │   │   ├── base_exceptions.py             # AppError, BadRequestError(400), NotFoundError(404), ConflictError(409), UnprocessableEntityError(422), ExternalServiceError(502), ServiceUnavailableError(503)
    │   │   └── handlers.py                    # init_exception_handlers(app) с traceId для 5xx
    │   ├── middlewares/
    │   │   ├── __init__.py
    │   │   └── logging_middleware.py          # LogRequestsMiddleware (метод, путь, статус, время в мс)
    │   ├── repositories/
    │   │   ├── __init__.py
    │   │   ├── telemetry_repository.py        # Кольцевые буферы 1s тиков и 1m записей + последний прогноз
    │   │   ├── event_repository.py            # Хранилище инцидентов с дедупликацией по (device_id, code)
    │   │   └── recording_repository.py        # Индексация CSV + .meta.json в data/recordings и data/uploads
    │   ├── routes/
    │   │   ├── __init__.py                    # Корневой router = APIRouter(prefix="/api/v1")
    │   │   ├── health_routes.py               # GET /health, GET /system/info, GET /models
    │   │   ├── session_routes.py              # POST /session/start-live, start-replay, upload, pause, resume, stop, reset; PATCH /session/speed; GET /session/state
    │   │   ├── telemetry_routes.py            # GET /telemetry/history
    │   │   ├── events_routes.py               # GET /events
    │   │   ├── thresholds_routes.py           # GET /thresholds, PATCH /thresholds
    │   │   ├── reports_routes.py              # GET /reports/export?format=json|csv
    │   │   └── stream_routes.py               # WS /ws/telemetry и SSE GET /stream/telemetry
    │   ├── schemas/
    │   │   ├── __init__.py
    │   │   ├── common_schemas.py              # ErrorResponse, ServerErrorResponse, ProgressOut, IssueOut
    │   │   ├── health_schemas.py              # HealthResponse, DeviceInfoOut, RecordingItemOut, SystemInfoResponse, ModelInfoOut, ModelsListResponse
    │   │   ├── session_schemas.py             # SessionStateEnum, SourceModeEnum, StartLiveRequest, StartReplayRequest, SpeedUpdateRequest, UploadConversionResponse, SessionStateOut
    │   │   ├── telemetry_schemas.py           # TelemetryTickOut, TelemetryMinuteOut, ForecastOut, CalibrationOut, TelemetryHistoryResponse
    │   │   ├── event_schemas.py               # HealthStatusEnum, EventSeverityEnum, HealthAssessmentOut, AlertEventOut, EventsListResponse
    │   │   ├── threshold_schemas.py           # GpuRuleEnum, ThresholdsOut, ThresholdsUpdateRequest
    │   │   └── stream_events.py               # StreamEventType(str, Enum), StreamEnvelope, SnapshotPayload, TickPayload, MinutePayload
    │   └── services/
    │       ├── __init__.py
    │       ├── sources/
    │       │   ├── __init__.py
    │       │   ├── base.py                    # ABC TelemetrySource (open, next_sample, close, metadata, progress)
    │       │   ├── live_linux_source.py       # Адаптер над Probe из linux_record.py v0.7.0 (NVIDIA/AMD/none)
    │       │   ├── csv_replay_source.py       # Воспроизведение Unified Format v1.0 CSV с ускорением и паузой
    │       │   └── imported_log_source.py     # Источник поверх сконвертированного через telemetry_importer CSV + .meta.json
    │       ├── feature_pipeline_service.py    # Обертка над realtime_features MinuteFeatureProcessor + калибровка T_base
    │       ├── predictor_service.py           # Predictor Protocol, KnpInferenceClient (:8001), PersistencePredictor, PredictorRouter с авто-fallback
    │       ├── alert_service.py               # Модуль определения перегрева OverheatingDetector + калибровка 3*sigma + EventJournal
    │       ├── import_service.py              # Интеграция telemetry_importer TelemetryPipeline (async wrapper + валидация)
    │       ├── report_service.py              # Генерация отчетов JSON и CSV с метаданными, событиями и историей
    │       ├── stream_broadcaster.py          # Pub/Sub рассылка событий в активные WebSocket и SSE очереди
    │       ├── system_service.py              # Инвентаризация железа (Probe.device()), доступных моделей и записей
    │       └── session_manager.py             # Оркестратор цикла мониторинга и конечного автомата сессии
    └── tests/
        ├── __init__.py
        ├── conftest.py                        # sys.path, FakeProbe, MockKnpTransport, AsyncClient фикстуры
        ├── test_static_frontend.py            # Проверка раздачи frontend/ через StaticFiles, MIME-типов и приоритета /api/v1
        ├── test_health_and_system.py          # /health, /system/info, /models, поведение без GPU
        ├── test_session_lifecycle.py          # start-live, start-replay, pause, resume, speed, stop, reset, 409
        ├── test_upload_and_import.py          # /session/upload через telemetry_importer (HWiNFO/AIDA64/Glances/Unified)
        ├── test_pipeline_and_fallback.py      # 1s -> realtime_features 1m -> KNP :8001 -> авто-fallback на persistence
        ├── test_alerts_and_thresholds.py      # 3*sigma, refined GPU rule (0x20), GET/PATCH /thresholds, дедупликация /events
        ├── test_reports_export.py             # /reports/export?format=json и format=csv
        └── test_ws_and_sse_stream.py          # WS snapshot/tick/minute/event/ping-pong и SSE поток
```

### 2.1 Раздача статического веб-интерфейса (`StaticFiles`) и порядок монтирования

В `app/main.py` статический каталог `frontend/` монтируется напрямую на корень `/` через `fastapi.staticfiles.StaticFiles(directory=..., html=True)`. Критически важно соблюдать строгий порядок регистрации маршрутов в Starlette/FastAPI:

1. Внутренние маршруты OpenAPI (`/docs`, `/redoc`, `/openapi.json`) регистрируются при создании `FastAPI(...)`.
2. Далее через `app.include_router(api_router)` подключаются **все** REST-маршруты `/api/v1/*`, резервный SSE-поток `GET /api/v1/stream/telemetry` и WebSocket-маршрут `WS /api/v1/ws/telemetry`.
3. Опциональный catch-all для неизвестных маршрутов `/api/{path:path}` гарантирует возврат JSON `404 {"detail": "Маршрут API не найден."}` вместо HTML-ответа.
4. И только **в самом конце** выполняется `app.mount("/", StaticFiles(directory=str(config.frontend_dir), html=True), name="frontend")`.

Если смонтировать `StaticFiles` на `"/"` раньше роутера API, перехватывающий префикс `"/"` начнет забирать запросы к `/api/v1/*` и `/api/v1/ws/telemetry`, возвращая `404`/`405` и блокируя WebSocket handshake. При правильном порядке:

- `GET /` отдает `frontend/index.html` (`text/html; charset=utf-8`);
- `GET /styles/tokens.css`, `/styles/global.css`, `/styles/dashboard.css` отдаются с `text/css`;
- `GET /js/main.js`, `/js/config.js`, `/js/api/client.js`, `/js/api/stream.js` и все остальные модули в `frontend/js/**` отдаются с корректным JavaScript MIME-типом (`application/javascript` или `text/javascript`), обязательным для `<script type="module">`;
- `GET /assets/logo.svg` отдается с `image/svg+xml`;
- `/api/v1/*`, `/api/v1/ws/telemetry`, `/docs` и `/openapi.json` обрабатываются роутерами FastAPI без конфликтов.

Рекомендуемая реализация `app/main.py`:

```python
from __future__ import annotations

import mimetypes
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import get_config
from app.core.lifespan import lifespan
from app.exceptions.base_exceptions import NotFoundError
from app.exceptions.handlers import init_exception_handlers
from app.middlewares.logging_middleware import LogRequestsMiddleware
from app.routes import router as api_router


def create_app() -> FastAPI:
    config = get_config()

    # Явно фиксируем MIME-типы для нативных ES-модулей и SVG,
    # чтобы браузер не блокировал <script type="module"> на хостах с урезанным mime.types.
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("image/svg+xml", ".svg")

    app = FastAPI(
        title="PC Hardware Health Monitor MVP",
        version=config.app_version,
        lifespan=lifespan,
    )

    init_exception_handlers(app)
    app.add_middleware(LogRequestsMiddleware)

    # Опциональный CORS для автономного предпросмотра статики через python3 -m http.server 8080
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 1. Сначала подключаем REST API, SSE и WebSocket (/api/v1/* и /api/v1/ws/telemetry)
    app.include_router(api_router)

    # 2. Защита от попадания несуществующих /api/* запросов в статический обработчик
    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    async def api_not_found(path: str) -> None:
        raise NotFoundError(f"Маршрут API /api/{path} не найден.")

    # 3. Строго ПОСЛЕ API и WebSocket монтируем статический фронтенд на корень "/"
    if config.serve_frontend and config.frontend_dir.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(config.frontend_dir), html=True),
            name="frontend",
        )

    return app


app = create_app()
```

---

## 3. Полная спецификация REST API, WebSocket и SSE

Базовый URL локального сервера: `http://127.0.0.1:8000`  
Точка входа веб-интерфейса: `http://127.0.0.1:8000/` (`frontend/index.html` через `StaticFiles`)  
Префикс всех маршрутов API: `/api/v1`  
Формат сериализации: UTF-8 JSON, ключи в `snake_case`, время строго в UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).

### 3.1 Общие правила контракта, Same-Origin и обработка ошибок

1. **Никаких `NaN` и `Infinity` в JSON:** отсутствующий датчик (например, нет GPU, либо нет прав root для `cpu_power_w`, либо недостаточно истории для 5-минутной дельты) всегда передается как `null`.
2. **Единый формат ошибок:**
   - Для клиентских ошибок `400`, `404`, `409`, `422`:
     ```json
     {
       "detail": "Невозможно поставить на паузу: активная сессия не запущена."
     }
     ```
   - Для ошибок валидации FastAPI (`422 Unprocessable Entity` при некорректной схеме Pydantic) возвращается стандартная структура FastAPI, а для доменных ошибок конвертации (`ConversionError` из `telemetry_importer`) допускается расширенное поле `issues`:
     ```json
     {
       "detail": "Отсутствуют обязательные поля единого формата: cpu_temp_c",
       "issues": [
         {
           "severity": "error",
           "code": "MISSING_MANDATORY",
           "message": "Не найден столбец температуры CPU"
         }
       ]
     }
     ```
   - Для серверных ошибок `500`, `502`, `503` (через `init_exception_handlers`):
     ```json
     {
       "detail": "Внутренняя ошибка сервера. Подробности записаны в журнал.",
       "traceId": "9f8c1d2e3a4b5c6d7e8f90123456789a"
     }
     ```
3. **Same-Origin и опциональный локальный CORS:**
   - В основном рабочем режиме FastAPI отдает `frontend/` на `http://127.0.0.1:8000/`, поэтому `frontend/js/config.js` использует пустой базовый префикс `""` (относительные запросы `/api/v1/...` и `ws://${window.location.host}/api/v1/ws/telemetry`), и CORS вообще не задействуется.
   - Для автономного предпросмотра статики отдельно от бэкенда через `python3 -m http.server 8080 --directory frontend` (с подключением по `?api=http://127.0.0.1:8000` или `window.__PC_MONITOR_API__`) в `CORSMiddleware` разрешены локальные источники `http://127.0.0.1:8080`, `http://localhost:8080` и регулярное выражение `allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?"`.

---

### 3.2 Базовые Pydantic v2 DTO (общие для REST и WebSocket)

```python
from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class SessionStateEnum(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


class SourceModeEnum(str, Enum):
    LIVE = "live"
    REPLAY = "replay"
    UPLOADED = "uploaded"


class HealthStatusEnum(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    CALIBRATING = "calibrating"
    UNKNOWN = "unknown"


class EventSeverityEnum(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class GpuRuleEnum(str, Enum):
    REFINED = "refined"
    BASE = "base"


class DeviceInfoOut(BaseModel):
    device_id: str = "pc1"
    device_type: str | None = None          # "ноутбук" | "настольный" | null
    model: str | None = None                # например "GIGABYTE G6 MF"
    cpu: str | None = None                  # например "Intel Core i5-13500H"
    gpu: str | None = None                  # null, если ПК без дискретной/читаемой GPU
    ram_gb: int | None = None
    os: str | None = None
    kernel: str | None = None
    timezone: str = "Asia/Yekaterinburg"
    admin_rights: bool = False
    gpu_backend: Literal["nvml", "amdgpu", "none"] = "none"

    model_config = ConfigDict(from_attributes=True)


class ThresholdsOut(BaseModel):
    cpu_warn_c: float | None = 82.0
    cpu_crit_c: float | None = 92.0
    gpu_warn_c: float | None = None
    gpu_crit_c: float | None = None
    gpu_power_limit_w: float | None = None
    deviation_sigma_k: float = 3.0
    deviation_cpu_c: float | None = None    # 3 * sigma после калибровки, иначе null
    deviation_gpu_c: float | None = None
    consecutive_minutes: int = 3
    gpu_rule: GpuRuleEnum = GpuRuleEnum.REFINED
    t_base_cpu_c: float | None = None
    t_base_gpu_c: float | None = None


class CalibrationOut(BaseModel):
    status: Literal["not_started", "calibrating", "calibrated"] = "not_started"
    pairs_collected: int = 0
    min_pairs_required: int = 5
    t_base_cpu_c: float | None = None
    t_base_gpu_c: float | None = None
    sigma_cpu_c: float | None = None
    deviation_cpu_c: float | None = None


class HealthAssessmentOut(BaseModel):
    status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    title: str = "Ожидание измерений"
    description: str = "Запустите мониторинг или воспроизведение записи."
    updated_at: str


class TelemetryTickOut(BaseModel):
    timestamp: str
    device_id: str
    source: Literal["pc", "m100"] = "pc"
    stage: str = ""
    cpu_temp_c: float | None = None
    cpu_temp_max_c: float | None = None
    cpu_util_pct: float | None = None
    mem_used_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_util_pct: float | None = None
    gpu_clock_mhz: int | None = None
    cpu_power_w: float | None = None
    cpu_freq_mhz: int | None = None
    cpu_throttle_cnt: int | None = None
    gpu_throttle_reasons: int | None = None


class TelemetryMinuteOut(TelemetryTickOut):
    cpu_temp_rel_c: float | None = None
    gpu_temp_rel_c: float | None = None
    cpu_temp_delta_1m: float | None = None
    cpu_temp_delta_5m: float | None = None
    cpu_util_delta_1m: float | None = None
    cpu_util_delta_5m: float | None = None
    mem_used_delta_1m: float | None = None
    mem_used_delta_5m: float | None = None
    gpu_temp_delta_1m: float | None = None
    gpu_temp_delta_5m: float | None = None
    gpu_util_delta_1m: float | None = None
    gpu_util_delta_5m: float | None = None
    predicted_cpu_temp_c: float | None = None  # прогноз, сделанный на t-1 для минуты t
    predicted_gpu_temp_c: float | None = None
    residual_cpu_c: float | None = None        # cpu_temp_c - predicted_cpu_temp_c
    health_status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    history_reset: bool = False
    reset_reason: str | None = None


class ForecastOut(BaseModel):
    timestamp: str                             # минута t, на основе которой сделан прогноз
    target_timestamp: str                      # целевая минута t+1
    pred_cpu_temp_c: float | None = None
    pred_gpu_temp_c: float | None = None
    lower_bound_c: float | None = None         # pred_cpu_temp_c - deviation_cpu_c
    upper_bound_c: float | None = None         # pred_cpu_temp_c + deviation_cpu_c
    model_name: str                            # "knp_snn" | "persistence"
    model_version: str | None = None
    is_fallback: bool = False


class AlertEventOut(BaseModel):
    id: str
    device_id: str
    severity: EventSeverityEnum
    status: Literal["active", "resolved"]
    code: str                                  # "dev_cpu", "fc_cpu", "crit_cpu_temp", ...
    title: str
    message: str
    started_at: str
    updated_at: str
    ended_at: str | None = None
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)


class ProgressOut(BaseModel):
    current_row: int = 0
    total_rows: int | None = None
    percent: float | None = None
    elapsed_s: float = 0.0
```

---

### 3.3 Сводная таблица всех эндпоинтов

| Группа | Метод | Путь | Коды ответа | Назначение |
|---|---|---|---|---|
| Health & System | `GET` | `/api/v1/health` | `200` | Проверка доступности сервера, статуса KNP `:8001` и датчиков |
| Health & System | `GET` | `/api/v1/system/info` | `200` | Информация о ПК, доступные датчики, пороги железа, список CSV-записей |
| Health & System | `GET` | `/api/v1/models` | `200` | Список моделей прогноза (KNP SNN, Persistence) и их статус |
| Session | `POST` | `/api/v1/session/start-live` | `200`, `400`, `409`, `503` | Запуск живого мониторинга Linux-датчиков (1 с) |
| Session | `POST` | `/api/v1/session/start-replay` | `200`, `400`, `404`, `409` | Запуск воспроизведения CSV-записи (с ускорением) |
| Session | `POST` | `/api/v1/session/upload` | `201`, `400`, `413`, `422` | Загрузка стороннего лога (HWiNFO/AIDA64/Glances/Unified) и конвертация `telemetry_importer` |
| Session | `POST` | `/api/v1/session/pause` | `200`, `409` | Пауза активного потока |
| Session | `POST` | `/api/v1/session/resume` | `200`, `409` | Продолжение потока с паузы |
| Session | `POST` | `/api/v1/session/stop` | `200` | Остановка потока с сохранением накопленной истории в памяти |
| Session | `POST` | `/api/v1/session/reset` | `200` | Полный сброс сессии, истории, буферов `realtime_features`, детектора перегрева и состояния KNP |
| Session | `PATCH` | `/api/v1/session/speed` | `200`, `400`, `409`, `422` | Изменение скорости воспроизведения (0.5x - 120x) |
| Session | `GET` | `/api/v1/session/state` | `200` | Полный снимок состояния текущей сессии |
| Telemetry & Alerts | `GET` | `/api/v1/telemetry/history` | `200`, `422` | История минутных (или секундных) замеров + последний прогноз |
| Telemetry & Alerts | `GET` | `/api/v1/events` | `200`, `422` | Журнал инцидентов и системных событий с фильтрацией |
| Telemetry & Alerts | `GET` | `/api/v1/thresholds` | `200` | Текущие пороги перегрева, параметры `3*sigma` и `T_base` |
| Telemetry & Alerts | `PATCH` | `/api/v1/thresholds` | `200`, `400`, `422` | Обновление порогов и правила GPU на лету |
| Reports | `GET` | `/api/v1/reports/export` | `200`, `400`, `422` | Скачивание отчета об отклонениях и телеметрии (`format=json\|csv`) |
| Real-Time Stream | `WS` | `/api/v1/ws/telemetry` | `101` | Основной двусторонний WebSocket-поток телеметрии и событий |
| Real-Time Stream | `GET` | `/api/v1/stream/telemetry` | `200` | Резервный односторонний SSE-поток (`text/event-stream`) |
| Static Web UI | `GET` | `/` (и `/{asset:path}`) | `200`, `404` | Раздача статического веб-интерфейса (`frontend/index.html`, `styles/*`, `js/**`, `assets/*`) через `StaticFiles` (монтируется последним) |

---

### 3.4 Детальная спецификация: Health & Capabilities

#### `GET /api/v1/health`

Проверяет состояние локального сервера, подключение к KNP-контейнеру и наличие живых датчиков. Вызывается модулем `frontend/js/api/client.js` при открытии страницы (если эндпоинт недоступен, интерфейс автоматически переходит в автономный демо-режим) и для отображения индикаторов верхней панели (`frontend/js/components/topbar.js`).

- **Ответ `200 OK` (`HealthResponse`):**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "uptime_s": 412.5,
  "knp_connected": true,
  "knp_status": "online",
  "knp_latency_ms": 4.2,
  "active_model": "knp_snn",
  "model_version": "snn-m100-apr2022-v1",
  "live_sensors_available": true,
  "gpu_backend": "nvml"
}
```
Если KNP недоступен (`127.0.0.1:8001` не отвечает), сервер все равно возвращает `200 OK`, но со статусом `"status": "degraded"`, `"knp_connected": false`, `"knp_status": "offline"`, `"active_model": "persistence"`.

#### `GET /api/v1/system/info`

Возвращает паспорт оборудования (получается через `Probe.device()` и `Probe.thresholds`), список доступных полей датчиков, список поддерживаемых адаптеров импорта `telemetry_importer` и каталог готовых CSV-записей для режима воспроизведения.

- **Ответ `200 OK` (`SystemInfoResponse`):**
```json
{
  "device": {
    "device_id": "pc2",
    "device_type": "ноутбук",
    "model": "GIGABYTE G6 MF",
    "cpu": "12th Gen Intel(R) Core(TM) i5-13500H",
    "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
    "ram_gb": 16,
    "os": "Ubuntu 24.04.1 LTS",
    "kernel": "6.8.0-49-generic",
    "timezone": "Asia/Yekaterinburg",
    "admin_rights": false,
    "gpu_backend": "nvml"
  },
  "hardware_thresholds": {
    "cpu_warn_c": 82.0,
    "cpu_crit_c": 92.0,
    "gpu_warn_c": 77.0,
    "gpu_crit_c": 87.0,
    "gpu_power_limit_w": 75.0,
    "deviation_sigma_k": 3.0,
    "deviation_cpu_c": null,
    "deviation_gpu_c": null,
    "consecutive_minutes": 3,
    "gpu_rule": "refined",
    "t_base_cpu_c": null,
    "t_base_gpu_c": null
  },
  "fields_available": [
    "cpu_temp_c",
    "cpu_temp_max_c",
    "cpu_util_pct",
    "mem_used_pct",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_util_pct",
    "gpu_clock_mhz",
    "cpu_freq_mhz",
    "cpu_throttle_cnt",
    "gpu_throttle_reasons"
  ],
  "supported_import_sources": [
    "auto",
    "unified",
    "hwinfo",
    "aida64",
    "glances",
    "nvidia_smi"
  ],
  "available_recordings": [
    {
      "file_id": "rec_pc2_demo_20261107",
      "filename": "pc2_20261107_100734.csv",
      "device_id": "pc2",
      "rows": 2116,
      "duration_s": 2116,
      "step_s": 1,
      "has_meta": true,
      "has_gpu": true,
      "source_tool": "linux_telemetry_inventory"
    }
  ]
}
```
На ПК без видеокарты `device.gpu` равно `null`, `device.gpu_backend` равно `"none"`, `hardware_thresholds.gpu_warn_c`/`gpu_crit_c` равны `null`, а `fields_available` содержит только поля CPU и RAM.

#### `GET /api/v1/models`

Возвращает список доступных движков прогноза температуры на `+1` минуту.

- **Ответ `200 OK` (`ModelsListResponse`):**
```json
{
  "active_model": "knp_snn",
  "items": [
    {
      "id": "knp_snn",
      "name": "Спайковая нейросеть (KNP)",
      "active": true,
      "available": true,
      "version": "snn-m100-apr2022-v1",
      "endpoint": "http://127.0.0.1:8001/predict",
      "description": "Спайковая сеть в Docker-контейнере Kaspersky Neuromorphic Platform (прогноз изменения температуры CPU на +1 мин)."
    },
    {
      "id": "persistence",
      "name": "Базовая модель (температура не изменится)",
      "active": false,
      "available": true,
      "version": "1.0",
      "endpoint": null,
      "description": "Встроенная планка T(t+1) = T(t), автоматически включается при недоступности KNP."
    }
  ]
}
```

---

### 3.5 Детальная спецификация: Telemetry Session Lifecycle

#### `POST /api/v1/session/start-live`

Запускает живой опрос датчиков Linux с шагом 1 секунда. Если активна другая сессия, возвращает `409 Conflict` (либо останавливает завершенную/ошибочную сессию).

- **Тело запроса (`StartLiveRequest`):**
```json
{
  "device_id": "pc1",
  "gpu_backend": "auto",
  "model": "auto",
  "calibration_file_id": "rec_pc1_calib_calm",
  "t_base_cpu_c": null,
  "t_base_gpu_c": null
}
```
  - `device_id`: строка по шаблону `^pc\d+$`, по умолчанию `"pc1"`.
  - `gpu_backend`: `"auto" | "nvidia" | "amd" | "none"`, по умолчанию `"auto"`.
  - `model`: `"auto" | "knp_snn" | "persistence"`, по умолчанию `"auto"` (использовать KNP при доступности, иначе `persistence`).
  - `calibration_file_id`: опциональный идентификатор ранней калибровочной записи для расчета `T_base` и `sigma`.
  - `t_base_cpu_c`, `t_base_gpu_c`: опциональные ручные базовые температуры.
- **Коды ответа:** `200 OK` (`SessionStateOut`), `400 Bad Request` (невалидный `device_id`), `409 Conflict` (сессия уже запущена), `503 Service Unavailable` (на хосте не найдено ни одного датчика температуры CPU).

#### `POST /api/v1/session/start-replay`

Запускает воспроизведение готового CSV (из `data/recordings/` или ранее загруженного через `/session/upload` в `data/uploads/`) через тот же конвейер `MinuteFeatureProcessor`, что и живые датчики.

- **Тело запроса (`StartReplayRequest`):**
```json
{
  "file_id": "rec_pc2_demo_20261107",
  "speed": 30.0,
  "model": "auto",
  "loop": false,
  "calibration_file_id": "rec_pc2_calib_20261107"
}
```
  - `speed`: число `float`, строго в диапазоне `[0.5, 120.0]` (`1.0` = реальное время 1 строка/с; `60.0` = 1 минута записи за 1 секунду реального времени для быстрой демонстрации).
- **Коды ответа:** `200 OK` (`SessionStateOut`), `404 Not Found` (файл `file_id` не найден), `409 Conflict` (сессия уже запущена), `422 Unprocessable Entity` (файл не проходит проверку формата).

#### `POST /api/v1/session/upload`

Принимает файл лога сторонней программы (HWiNFO64, AIDA64, Glances, NVIDIA-SMI) либо готовый CSV единого формата v1.0, конвертирует его через пакет `telemetry_importer`, сохраняет пару `<stem>.csv` + `<stem>.meta.json` в `data/uploads/`, регистрирует `file_id` и при `auto_start=true` сразу запускает воспроизведение.

- **Тип запроса:** `multipart/form-data`
  - `file` (`UploadFile`, обязательный): CSV/TXT файл телеметрии (лимит по умолчанию 50 МБ, задается в `Config.max_upload_bytes`).
  - `meta_file` (`UploadFile`, опциональный): сопутствующий `.meta.json` для файлов единого формата.
  - `enrich_gpu_file` (`UploadFile`, опциональный): дополнительный CSV NVIDIA-SMI для обогащения Glances.
  - `source` (`Form`, по умолчанию `"auto"`): `"auto" | "unified" | "hwinfo" | "aida64" | "glances" | "nvidia_smi"`.
  - `device_id` (`Form`, по умолчанию `"pc1"`): строка `^pc\d+$`.
  - `timezone` (`Form`, по умолчанию `"Asia/Yekaterinburg"`): IANA-зона или смещение (`+05:00`, `UTC`).
  - `allow_partial` (`Form`, по умолчанию `false`): разрешить импорт при отсутствии части обязательных полей.
  - `auto_start` (`Form`, по умолчанию `false`): сразу стартовать воспроизведение после конвертации.
  - `speed` (`Form`, по умолчанию `10.0`): скорость воспроизведения при `auto_start=true`.
- **Ответ `201 Created` (`UploadConversionResponse`):**
```json
{
  "file_id": "upl_pc1_20261206_114500_a1b2",
  "filename": "hwinfo_session.csv",
  "adapter_name": "hwinfo",
  "tool_name": "HWiNFO64",
  "device_id": "pc1",
  "step_s": 1,
  "rows_written": 1820,
  "fields_available": [
    "cpu_temp_c",
    "cpu_temp_max_c",
    "cpu_util_pct",
    "mem_used_pct",
    "cpu_freq_mhz"
  ],
  "has_gpu": false,
  "issues": [
    {
      "severity": "info",
      "code": "DEDUPLICATED_TIMESTAMPS",
      "message": "Объединено 2 строк с одинаковой секундой UTC (усреднение показаний)",
      "row_number": null,
      "column": null
    }
  ],
  "session": null
}
```
- **Коды ответа:** `201 Created`, `400 Bad Request` (пустой файл, неверный `device_id`/`timezone`), `413 Payload Too Large`, `422 Unprocessable Entity` (`ConversionError` из `telemetry_importer` с массивом `issues`).

#### `POST /api/v1/session/pause` и `POST /api/v1/session/resume`

- `POST /api/v1/session/pause`: ставит цикл чтения/воспроизведения на паузу (`RUNNING -> PAUSED`). В режиме `LIVE` приостанавливает рассылку и чтение, в режиме `REPLAY`/`UPLOADED` замораживает курсор на текущей строке. Возвращает `200 OK` (`SessionStateOut`) или `409 Conflict`, если сессия не в состоянии `running`.
- `POST /api/v1/session/resume`: снимает паузу (`PAUSED -> RUNNING`). Возвращает `200 OK` (`SessionStateOut`) или `409 Conflict`, если сессия не в состоянии `paused`.

#### `POST /api/v1/session/stop` и `POST /api/v1/session/reset`

- `POST /api/v1/session/stop`: корректно завершает фоновую задачу источника, закрывает `Probe`/файл и переводит сессию в `IDLE`, сохраняя в памяти накопленную историю телеметрии и журнал событий (чтобы пользователь мог изучить график и скачать отчет). Возвращает `200 OK` (`SessionStateOut`).
- `POST /api/v1/session/reset`: останавливает активную сессию, очищает кольцевые буферы `TelemetryRepository` и журнал `EventRepository`, вызывает `MinuteFeatureProcessor.reset_all(keep_baselines=False)`, вызывает `KnpInferenceClient.reset(device_id)` и сбрасывает счетчики `AlertService`, переводит сессию в `IDLE` и рассылает WS-событие `status`. Возвращает `200 OK` (`SessionStateOut`).

#### `PATCH /api/v1/session/speed`

Меняет скорость воспроизведения на лету без остановки сессии (применимо к режимам `replay` и `uploaded`).

- **Тело запроса (`SpeedUpdateRequest`):**
```json
{
  "speed": 60.0
}
```
- **Коды ответа:** `200 OK` (`SessionStateOut`), `409 Conflict` (режим `live` или сессия не активна), `422 Unprocessable Entity` (`speed` вне диапазона `[0.5, 120.0]`).

#### `GET /api/v1/session/state`

Возвращает полное актуальное состояние сессии, устройства, модели, калибровки, последнего тика, последней минуты и прогноза.

- **Ответ `200 OK` (`SessionStateOut`):**
```json
{
  "session_id": "sess_20261206_120000_f4a1",
  "state": "running",
  "mode": "replay",
  "file_id": "rec_pc2_demo_20261107",
  "filename": "pc2_20261107_100734.csv",
  "device": {
    "device_id": "pc2",
    "device_type": "ноутбук",
    "model": "GIGABYTE G6 MF",
    "cpu": "Intel Core i5-13500H",
    "gpu": "NVIDIA GeForce RTX 4050 Laptop",
    "ram_gb": 16,
    "os": "Ubuntu 24.04",
    "kernel": "6.8.0",
    "timezone": "Asia/Yekaterinburg",
    "admin_rights": false,
    "gpu_backend": "nvml"
  },
  "speed": 30.0,
  "progress": {
    "current_row": 960,
    "total_rows": 2116,
    "percent": 45.4,
    "elapsed_s": 32.0
  },
  "active_model": "knp_snn",
  "model_version": "snn-m100-apr2022-v1",
  "knp_connected": true,
  "calibration": {
    "status": "calibrated",
    "pairs_collected": 35,
    "min_pairs_required": 5,
    "t_base_cpu_c": 49.4,
    "t_base_gpu_c": 44.1,
    "sigma_cpu_c": 1.17,
    "deviation_cpu_c": 3.5
  },
  "health": {
    "status": "warning",
    "reasons": ["dev_cpu", "fc_cpu"],
    "title": "Обнаружен нетипичный рост температуры",
    "description": "Температура CPU на 6.4 °C выше прогноза 3 мин подряд. Прогноз CPU (89.5 °C) превышает порог предупреждения 82.0 °C.",
    "updated_at": "2026-11-07T09:35:00Z"
  },
  "thresholds": {
    "cpu_warn_c": 82.0,
    "cpu_crit_c": 92.0,
    "gpu_warn_c": 81.0,
    "gpu_crit_c": 91.0,
    "gpu_power_limit_w": 75.0,
    "deviation_sigma_k": 3.0,
    "deviation_cpu_c": 3.5,
    "deviation_gpu_c": null,
    "consecutive_minutes": 3,
    "gpu_rule": "refined",
    "t_base_cpu_c": 49.4,
    "t_base_gpu_c": 44.1
  },
  "latest_tick": {
    "timestamp": "2026-11-07T09:35:59Z",
    "device_id": "pc2",
    "source": "pc",
    "stage": "poor_cooling",
    "cpu_temp_c": 88.2,
    "cpu_temp_max_c": 91.0,
    "cpu_util_pct": 40.2,
    "mem_used_pct": 32.1,
    "gpu_temp_c": 50.0,
    "gpu_power_w": 35.0,
    "gpu_util_pct": 15.0,
    "gpu_clock_mhz": 975,
    "cpu_power_w": null,
    "cpu_freq_mhz": 3420,
    "cpu_throttle_cnt": 0,
    "gpu_throttle_reasons": 0
  },
  "latest_minute": {
    "timestamp": "2026-11-07T09:35:00Z",
    "device_id": "pc2",
    "source": "pc",
    "stage": "poor_cooling",
    "cpu_temp_c": 88.0,
    "cpu_temp_max_c": 91.0,
    "cpu_util_pct": 40.0,
    "mem_used_pct": 32.0,
    "gpu_temp_c": 50.0,
    "gpu_power_w": 35.0,
    "gpu_util_pct": 15.0,
    "gpu_clock_mhz": 975,
    "cpu_power_w": null,
    "cpu_freq_mhz": 3410,
    "cpu_throttle_cnt": 0,
    "gpu_throttle_reasons": 0,
    "cpu_temp_rel_c": 38.6,
    "gpu_temp_rel_c": 5.9,
    "cpu_temp_delta_1m": 3.0,
    "cpu_temp_delta_5m": 36.4,
    "cpu_util_delta_1m": 2.0,
    "cpu_util_delta_5m": 22.0,
    "mem_used_delta_1m": 0.0,
    "mem_used_delta_5m": 0.2,
    "gpu_temp_delta_1m": 0.0,
    "gpu_temp_delta_5m": 0.0,
    "gpu_util_delta_1m": 0.0,
    "gpu_util_delta_5m": 0.0,
    "predicted_cpu_temp_c": 81.6,
    "predicted_gpu_temp_c": 50.0,
    "residual_cpu_c": 6.4,
    "health_status": "warning",
    "reasons": ["dev_cpu", "fc_cpu"],
    "history_reset": false,
    "reset_reason": null
  },
  "forecast": {
    "timestamp": "2026-11-07T09:35:00Z",
    "target_timestamp": "2026-11-07T09:36:00Z",
    "pred_cpu_temp_c": 89.5,
    "pred_gpu_temp_c": 50.0,
    "lower_bound_c": 86.0,
    "upper_bound_c": 93.0,
    "model_name": "knp_snn",
    "model_version": "snn-m100-apr2022-v1",
    "is_fallback": false
  },
  "error_message": null
}
```

---

### 3.6 Детальная спецификация: Telemetry Data, Events, Thresholds & Reports

#### `GET /api/v1/telemetry/history`

Возвращает историю замеров для отрисовки главного SVG-графика (`frontend/js/components/chart.js`, 15 или 30 минут) и мини-спарклайнов CPU/Память/GPU (`frontend/js/components/rail.js`).

- **Query-параметры:**
  - `resolution`: `"minute" | "second"` (по умолчанию `"minute"`).
  - `limit`: целое `1..1440` (по умолчанию `60`).
  - `since`: опциональная UTC метка ISO-8601 (`2026-11-07T09:00:00Z`), возвращаются точки строго новее `since`.
- **Ответ `200 OK` (`TelemetryHistoryResponse`):**
```json
{
  "device_id": "pc2",
  "resolution": "minute",
  "items": [
    {
      "timestamp": "2026-11-07T09:34:00Z",
      "device_id": "pc2",
      "source": "pc",
      "stage": "poor_cooling",
      "cpu_temp_c": 85.0,
      "cpu_temp_max_c": 88.2,
      "cpu_util_pct": 38.0,
      "mem_used_pct": 32.0,
      "gpu_temp_c": 50.0,
      "gpu_power_w": 35.0,
      "gpu_util_pct": 15.0,
      "gpu_clock_mhz": 975,
      "cpu_power_w": null,
      "cpu_freq_mhz": 3400,
      "cpu_throttle_cnt": 0,
      "gpu_throttle_reasons": 0,
      "cpu_temp_rel_c": 35.6,
      "gpu_temp_rel_c": 5.9,
      "cpu_temp_delta_1m": 3.5,
      "cpu_temp_delta_5m": 33.4,
      "cpu_util_delta_1m": 1.5,
      "cpu_util_delta_5m": 20.0,
      "mem_used_delta_1m": 0.0,
      "mem_used_delta_5m": 0.2,
      "gpu_temp_delta_1m": 0.0,
      "gpu_temp_delta_5m": 0.0,
      "gpu_util_delta_1m": 0.0,
      "gpu_util_delta_5m": 0.0,
      "predicted_cpu_temp_c": 79.1,
      "predicted_gpu_temp_c": 50.0,
      "residual_cpu_c": 5.9,
      "health_status": "warning",
      "reasons": ["fc_cpu"],
      "history_reset": false,
      "reset_reason": null
    }
  ],
  "forecast": {
    "timestamp": "2026-11-07T09:35:00Z",
    "target_timestamp": "2026-11-07T09:36:00Z",
    "pred_cpu_temp_c": 89.5,
    "pred_gpu_temp_c": 50.0,
    "lower_bound_c": 86.0,
    "upper_bound_c": 93.0,
    "model_name": "knp_snn",
    "model_version": "snn-m100-apr2022-v1",
    "is_fallback": false
  },
  "thresholds": {
    "cpu_warn_c": 82.0,
    "cpu_crit_c": 92.0,
    "gpu_warn_c": 81.0,
    "gpu_crit_c": 91.0,
    "gpu_power_limit_w": 75.0,
    "deviation_sigma_k": 3.0,
    "deviation_cpu_c": 3.5,
    "deviation_gpu_c": null,
    "consecutive_minutes": 3,
    "gpu_rule": "refined",
    "t_base_cpu_c": 49.4,
    "t_base_gpu_c": 44.1
  },
  "calibration": {
    "status": "calibrated",
    "pairs_collected": 35,
    "min_pairs_required": 5,
    "t_base_cpu_c": 49.4,
    "t_base_gpu_c": 44.1,
    "sigma_cpu_c": 1.17,
    "deviation_cpu_c": 3.5
  },
  "total": 31
}
```

#### `GET /api/v1/events`

Возвращает журнал событий (инциденты перегрева, предупреждения по отклонению, переключения на резервную модель, завершение калибровки), отсортированный по убыванию `started_at` (новые сверху). Отображается компонентом `frontend/js/components/events.js`.

- **Query-параметры:**
  - `severity`: опциональный фильтр `"info" | "warning" | "critical"`.
  - `active_only`: `bool` (по умолчанию `false`).
  - `limit`: `1..500` (по умолчанию `100`).
  - `offset`: `>= 0` (по умолчанию `0`).
- **Ответ `200 OK` (`EventsListResponse`):**
```json
{
  "items": [
    {
      "id": "evt_01JFD3K8A7B2",
      "device_id": "pc2",
      "severity": "warning",
      "status": "active",
      "code": "dev_cpu",
      "title": "Аномальный нагрев CPU",
      "message": "Температура CPU на 6.4 °C выше прогноза 3 мин подряд (порог 3.5 °C).",
      "started_at": "2026-11-07T09:35:00Z",
      "updated_at": "2026-11-07T09:35:00Z",
      "ended_at": null,
      "metrics_snapshot": {
        "cpu_temp_c": 88.0,
        "cpu_temp_max_c": 91.0,
        "predicted_cpu_temp_c": 81.6,
        "residual_cpu_c": 6.4
      }
    }
  ],
  "total": 1,
  "active_count": 1,
  "limit": 100,
  "offset": 0
}
```

#### `GET /api/v1/thresholds` и `PATCH /api/v1/thresholds`

Позволяют просматривать и корректировать температурные пороги, ширину коридора `k * sigma`, число минут подтверждения, правило GPU (`refined`/`base`) и базовую температуру `T_base` (модальное окно `frontend/js/components/thresholdsModal.js`).

- **Тело запроса `PATCH /api/v1/thresholds` (`ThresholdsUpdateRequest`):**
```json
{
  "cpu_warn_c": 80.0,
  "cpu_crit_c": 90.0,
  "deviation_cpu_c": 4.0,
  "consecutive_minutes": 3,
  "gpu_rule": "refined"
}
```
- **Валидация:** если переданы оба порога, обязательна проверка `cpu_warn_c < cpu_crit_c` и `gpu_warn_c < gpu_crit_c` (иначе `400 Bad Request`). При изменении `t_base_cpu_c` или `t_base_gpu_c` сразу обновляется `DeviceBaseline` в `MinuteFeatureProcessor`.
- **Ответ `200 OK`:** обновленный объект `ThresholdsOut`.

#### `GET /api/v1/reports/export?format=json|csv&include_telemetry=true`

Формирует и отдает файл отчета об отклонениях и показателях за текущую сессию (обрабатывается в `frontend/js/api/client.js` и `frontend/js/utils/export.js`).

- **Query-параметры:**
  - `format`: `"json" | "csv"` (по умолчанию `"json"`).
  - `include_telemetry`: `bool` (по умолчанию `true`, включает массив минутных точек в JSON; в CSV экспортируется журнал событий, а при `include_telemetry=false` только сводка событий).
- **Заголовки ответа:**
  - `Content-Type`: `application/json; charset=utf-8` или `text/csv; charset=utf-8`.
  - `Content-Disposition`: `attachment; filename="pc-health-report-pc2-20261206_120500.json"` (или `.csv`).
- **Структура JSON-отчета:**
```json
{
  "report_version": "1.0",
  "generated_at": "2026-12-06T12:05:00Z",
  "session": {
    "session_id": "sess_20261206_120000_f4a1",
    "mode": "replay",
    "filename": "pc2_20261107_100734.csv",
    "active_model": "knp_snn",
    "model_version": "snn-m100-apr2022-v1"
  },
  "device": { "device_id": "pc2", "model": "GIGABYTE G6 MF" },
  "thresholds": { "cpu_warn_c": 82.0, "cpu_crit_c": 92.0, "deviation_cpu_c": 3.5 },
  "calibration": { "status": "calibrated", "t_base_cpu_c": 49.4, "sigma_cpu_c": 1.17 },
  "summary": {
    "minutes_total": 35,
    "events_total": 2,
    "warning_events": 1,
    "critical_events": 1,
    "max_cpu_temp_c": 95.0,
    "max_cpu_temp_max_c": 98.0,
    "max_gpu_temp_c": 62.4
  },
  "events": [
    {
      "id": "evt_01JFD3K8A7B2",
      "device_id": "pc2",
      "severity": "warning",
      "status": "resolved",
      "code": "dev_cpu",
      "title": "Аномальный нагрев CPU",
      "message": "Температура CPU на 6.4 °C выше прогноза 3 мин подряд (порог 3.5 °C).",
      "started_at": "2026-11-07T09:35:00Z",
      "updated_at": "2026-11-07T09:37:00Z",
      "ended_at": "2026-11-07T09:38:00Z",
      "metrics_snapshot": { "cpu_temp_c": 88.0, "predicted_cpu_temp_c": 81.6, "residual_cpu_c": 6.4 }
    }
  ],
  "telemetry_minutes": [
    {
      "timestamp": "2026-11-07T09:35:00Z",
      "device_id": "pc2",
      "cpu_temp_c": 88.0,
      "cpu_temp_max_c": 91.0,
      "predicted_cpu_temp_c": 81.6,
      "residual_cpu_c": 6.4,
      "health_status": "warning",
      "reasons": ["dev_cpu", "fc_cpu"]
    }
  ]
}
```

---

### 3.7 Детальная спецификация: Real-Time Stream (WebSocket и SSE)

#### `WS /api/v1/ws/telemetry?include_history=true&history_limit=30`

Основной канал реального времени. На стороне клиента модуль `frontend/js/api/stream.js` (через `buildWsUrl()` из `frontend/js/config.js`) автоматически формирует URL того же origin (`ws://${window.location.host}/api/v1/ws/telemetry`), отправляет heartbeat `{ "type": "ping" }` каждые 20 секунд, переподключается с экспоненциальной задержкой и при повторных сбоях WebSocket автоматически переключается на резервный SSE-канал.

Все сообщения имеют единую обертку (`StreamEnvelope` из `app/schemas/stream_events.py`):

```json
{
  "type": "snapshot | tick | minute | event | status | error | pong",
  "timestamp": "2026-11-07T09:35:00Z",
  "payload": {}
}
```

**Типы событий от сервера к клиенту:**

| `type` | Когда отправляется | Структура `payload` |
|---|---|---|
| `snapshot` | Сразу после подключения клиента (если `include_history=true`) | `{ "session": SessionStateOut, "history": TelemetryMinuteOut[], "events": AlertEventOut[] }` |
| `tick` | Каждую секунду (в replay масштабируется на `speed`) | `{ "tick": TelemetryTickOut, "progress": ProgressOut }` |
| `minute` | При закрытии каждой UTC-минуты в `realtime_features` + расчете прогноза и статуса | `{ "point": TelemetryMinuteOut, "forecast": ForecastOut \| null, "health": HealthAssessmentOut, "calibration": CalibrationOut }` |
| `event` | При открытии, обновлении или закрытии инцидента в детекторе перегрева (или системного события `knp_fallback` / `history_reset`) | `AlertEventOut` (клиент делает upsert по `id`, исключая дубли) |
| `status` | При любом изменении состояния сессии (`start`, `pause`, `resume`, `stop`, `reset`, `speed`, `completed`, `error`, изменение порогов) | `SessionStateOut` |
| `error` | При нефатальной ошибке (потеря одного датчика, таймаут KNP с переходом на fallback) или фатальной ошибке источника | `{ "code": "KNP_TIMEOUT", "detail": "...", "recoverable": true }` |
| `pong` | В ответ на клиентское `{ "type": "ping" }` | `{}` |

**Пример сообщения `minute` по WebSocket:**
```json
{
  "type": "minute",
  "timestamp": "2026-11-07T09:35:00Z",
  "payload": {
    "point": {
      "timestamp": "2026-11-07T09:35:00Z",
      "device_id": "pc2",
      "source": "pc",
      "stage": "poor_cooling",
      "cpu_temp_c": 88.0,
      "cpu_temp_max_c": 91.0,
      "cpu_util_pct": 40.0,
      "mem_used_pct": 32.0,
      "gpu_temp_c": 50.0,
      "gpu_power_w": 35.0,
      "gpu_util_pct": 15.0,
      "gpu_clock_mhz": 975,
      "cpu_power_w": null,
      "cpu_freq_mhz": 3410,
      "cpu_throttle_cnt": 0,
      "gpu_throttle_reasons": 0,
      "cpu_temp_rel_c": 38.6,
      "gpu_temp_rel_c": 5.9,
      "cpu_temp_delta_1m": 3.0,
      "cpu_temp_delta_5m": 36.4,
      "cpu_util_delta_1m": 2.0,
      "cpu_util_delta_5m": 22.0,
      "mem_used_delta_1m": 0.0,
      "mem_used_delta_5m": 0.2,
      "gpu_temp_delta_1m": 0.0,
      "gpu_temp_delta_5m": 0.0,
      "gpu_util_delta_1m": 0.0,
      "gpu_util_delta_5m": 0.0,
      "predicted_cpu_temp_c": 81.6,
      "predicted_gpu_temp_c": 50.0,
      "residual_cpu_c": 6.4,
      "health_status": "warning",
      "reasons": ["dev_cpu", "fc_cpu"],
      "history_reset": false,
      "reset_reason": null
    },
    "forecast": {
      "timestamp": "2026-11-07T09:35:00Z",
      "target_timestamp": "2026-11-07T09:36:00Z",
      "pred_cpu_temp_c": 89.5,
      "pred_gpu_temp_c": 50.0,
      "lower_bound_c": 86.0,
      "upper_bound_c": 93.0,
      "model_name": "knp_snn",
      "model_version": "snn-m100-apr2022-v1",
      "is_fallback": false
    },
    "health": {
      "status": "warning",
      "reasons": ["dev_cpu", "fc_cpu"],
      "title": "Обнаружен нетипичный рост температуры",
      "description": "Температура CPU на 6.4 °C выше прогноза 3 мин подряд.",
      "updated_at": "2026-11-07T09:35:00Z"
    },
    "calibration": {
      "status": "calibrated",
      "pairs_collected": 35,
      "min_pairs_required": 5,
      "t_base_cpu_c": 49.4,
      "t_base_gpu_c": 44.1,
      "sigma_cpu_c": 1.17,
      "deviation_cpu_c": 3.5
    }
  }
}
```

#### `GET /api/v1/stream/telemetry` (резервный SSE-канал)

Реализуется поверх той же очереди `StreamBroadcaster` через `StreamingResponse(media_type="text/event-stream")` с заголовками против буферизации (`Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, `Connection: keep-alive`). Каждый фрейм имеет вид:

```text
event: minute
data: {"type":"minute","timestamp":"2026-11-07T09:35:00Z","payload":{...}}

```
При отсутствии событий в течение 15 секунд сервер отправляет SSE-комментарий `: keepalive\n\n`, чтобы браузер не разрывал соединение.

---

## 4. Внутренние интеграции и конвейер обработки данных

Все три режима источника (`live`, `replay`, `uploaded`) приводятся к единому 1-секундному словарю `Unified Format v1.0` и проходят через один и тот же асинхронный конвейер внутри `SessionManager`.

### 4.1 Живые датчики Linux (`LiveLinuxSource` поверх `Probe` v0.7.0)

Используется готовый модуль `tools/recording/linux_telemetry_inventory_v0.7.0/linux_record.py` (версия `0.7.0`), который уже решает главные проблемы живого сбора:

- **Чтение в памяти без подпроцессов:** источники обнаруживаются один раз в `Probe.__init__(root="/", gpu_backend=...)`, после чего `Probe.poll()` читает напрямую из `/sys/class/hwmon` (`coretemp` для Intel, `k10temp` Tctl для AMD), `psutil` (`cpu_times_percent`, `virtual_memory` через `1 - free/total`), `/sys/devices/system/cpu/*/cpufreq`, `thermal_throttle`, `powercap/intel-rapl` (только если `euid == 0`).
- **Полная поддержка NVIDIA, AMD и ПК без GPU:**
  - `gpu_backend="auto"` пробует `Gpu.open()` (NVIDIA NVML через `pynvml`), при отсутствии переходит на `AmdGpu.open()` (`/sys/class/drm/cardN/device` + `amdgpu`/`radeon` hwmon, без прав root), а если дискретной/поддерживаемой GPU нет - устанавливает `probe.gpu_backend = "none"` без падений.
  - Можно принудительно передать `"nvidia"`, `"amd"` или `"none"` (например, для проверки сценария CPU-only).
- **Работа без прав `root`:** если RAPL недоступен, `cpu_power_w` не попадает в `probe.available` и отдается как `null`; все остальные обязательные поля (`cpu_temp_c`, `cpu_temp_max_c`, `cpu_util_pct`, `mem_used_pct`) читаются от обычного пользователя.
- **Подавление переходного процесса пробуждения NVIDIA GPU:** при старте `LiveLinuxSource.open()` выполняет `probe.settle_gpu(...)` и `probe.prime()` в пуле потоков (`await asyncio.to_thread(...)`), чтобы не блокировать event loop FastAPI и не пропустить ложный бит `0x20` (`SwThermalSlowdown`) в первые секунды пробуждения из D3cold.
- **Санитизация значений:** каждое поле очищается функцией `clean(field, value, power_limit)` (включая фильтр `gpu_power_w > 1.5 * gpu_power_limit_w`), поэтому мусорные всплески превращаются в `None`, а не ломают модель и графики.
- **Асинхронная изоляция:** каждый секундный вызов `probe.poll()` выполняется через `await asyncio.to_thread(self._probe.poll)` по выровненной UTC-секунде; в `close()` гарантированно вызывается `probe.close()` (`nvmlShutdown`).

### 4.2 Воспроизведение CSV и импорт сторонних логов (`telemetry_importer`)

- **`CsvReplaySource`:** читает любой CSV единого формата v1.0 и сопутствующий `.meta.json` (если есть). Поддерживает:
  - регулируемую задержку между строками `dt_sleep = step_s / speed` (`speed` меняется на лету без перезапуска);
  - мгновенную паузу/возобновление через `asyncio.Event`;
  - автоматическую загрузку аппаратных порогов (`cpu_crit_c`, `cpu_warn_c`, `gpu_crit_c`, `gpu_warn_c`, `gpu_power_limit_w`) и паспорта `device` из `.meta.json`;
  - корректную обработку как 1-секундных файлов (`step_s == 1`), так и уже агрегированных 1-минутных CSV (`step_s == 60`).
- **`ImportService` и `ImportedLogSource` (интеграция конвертера `telemetry_importer`):**
  - При вызове `POST /api/v1/session/upload` сервис сохраняет загруженные байты во временный файл и определяет режим:
    - если `source == "unified"` (или заголовок уже совпадает с 16 столбцами `unified_format.FIELDS`), выполняет проверку через `unified_format.check_rows(...)` и сохраняет файл в `data/uploads/`;
    - иначе вызывает `telemetry_importer.TelemetryPipeline().run(tmp_path, PipelineConfig(...))` через `await asyncio.to_thread(...)`.
  - Поддерживаются все адаптеры конвертера: `auto`, `hwinfo`, `aida64`, `glances`, `nvidia_smi`, а также опциональное обогащение GPU (`enrich_gpu_path`) для связки `Glances + NVIDIA-SMI`.
  - Исключение `telemetry_importer.ConversionError` перехватывается и преобразуется в `UnprocessableEntityError` (`HTTP 422`) с подробным списком `report.issues` для отображения пользователю в веб-интерфейсе.
  - После успешной конвертации результат (`csv_path`, `meta_path`, `report_path`) регистрируется в `RecordingRepository`, после чего `ImportedLogSource` (наследник `CsvReplaySource`) воспроизводит его точно так же, как нативные записи.

### 4.3 Потоковая агрегация и расчет минутных признаков (`realtime_features`)

Бэкенд подключает готовый модуль минутных признаков `realtime_features` без переписывания формул:

```python
from realtime_features import (
    DeviceBaseline,
    MinuteFeatureProcessor,
    MinuteFeatureRecord,
    ProcessorConfig,
    RealtimeFeaturePipeline,  # семантический псевдоним MinuteFeatureProcessor
    fit_baseline_from_csv,
)
```

Ключевые правила интеграции в `FeaturePipelineService`:

1. **Единый путь для всех режимов:** и `LiveLinuxSource`, и `CsvReplaySource`/`ImportedLogSource` передают каждую 1-секундную строку в `processor.push(sample)` (либо пакетами в `push_many()`, а при завершении потока вызывается `processor.flush(device_id)`). Это гарантирует полное численное совпадение (`max_abs_diff <= 1e-9`) между живым режимом, воспроизведением CSV (`iter_csv`/`process_csv`) и пакетной обработкой `unified_format.py`.
2. **Конфигурация процессора:**
   ```python
   ProcessorConfig(
       min_samples_per_min=30,
       fill_limit_min=3,
       max_gap_min=3,
       history_window_min=10,
       enable_online_baseline_fallback=True,
       online_baseline_min_minutes=5,
       online_baseline_method="median",
   )
   ```
3. **Калибровка `T_base`:**
   - Если при старте передан `calibration_file_id`, вызывается `processor.fit_baseline_from_csv(calib_path, device_id=..., method="median", stages=("idle", "normal"))`.
   - Если переданы ручные `t_base_cpu_c` / `t_base_gpu_c`, они устанавливаются через `processor.set_baseline(device_id, DeviceBaseline(...))`.
   - Если калибровка не задана заранее, включен встроенный online-fallback (медиана первых 5 спокойных минут `idle`/`normal` или без метки этапа).
4. **Продвижение часов при зависании датчика:** в живом режиме раз в 5 секунд таймер вызывает `processor.advance_clock(device_id, now_utc)`, чтобы незавершенная минута закрылась вовремя, а обрыв датчиков дольше 3 минут вызвал чистый сброс истории (`history_reset=True`, `reset_reason="gap_exceeded"`).
5. **Вектор признаков для моделей и флаги заполнения:** для каждой выпущенной `MinuteFeatureRecord` (frozen dataclass с метаданными `sample_count`, `is_filled`, `filled_fields`, `history_reset`, `reset_reason`) формируется словарь `record.to_model_dict(include_gpu=record.has_gpu())`:
   - Обязательное ядро CPU+RAM (10 признаков, работает на любом ПК): `cpu_temp_c`, `cpu_temp_rel_c`, `cpu_temp_delta_1m`, `cpu_temp_delta_5m`, `cpu_util_pct`, `cpu_util_delta_1m`, `cpu_util_delta_5m`, `mem_used_pct`, `mem_used_delta_1m`, `mem_used_delta_5m`.
   - Опциональный блок GPU (9 признаков, `null` при отсутствии видеокарты): `gpu_temp_c`, `gpu_temp_rel_c`, `gpu_temp_delta_1m`, `gpu_temp_delta_5m`, `gpu_util_pct`, `gpu_util_delta_1m`, `gpu_util_delta_5m`, `gpu_power_w`, `gpu_clock_mhz`.
   - Флаги `record.is_filled` и `record.filled_fields` передаются в `AlertService`, чтобы критический порог температуры проверялся строго по реально измеренным минутам, а не по forward-filled значениям. Для экспорта в CSV используется `record.to_unified_row()` (проходит `unified_format.check_rows(step_s=60)` без ошибок).
6. **Синхронизация сбросов:** если `record.history_reset` равно `True` (`reset_reason` принимает одно из значений `"gap_exceeded"`, `"timestamp_rollback"`, `"restart"`, `"manual_reset"`), `SessionManager` автоматически вызывает `await predictor_router.reset(device_id)`, сбрасывает счетчики подряд идущих отклонений в `AlertService` и добавляет информационное событие `history_reset` в журнал. При явном `POST /api/v1/session/reset` вызывается `processor.reset_device(device_id, keep_baseline=False, reason="manual_reset")` (или `reset_all`).

### 4.4 Клиент KNP-сервиса прогноза (`127.0.0.1:8001`) и отказоустойчивый fallback

Гибридная модель запускается в сервисе [`knp-inference`](../knp_inference/README.md): CNN выполняется в ONNX Runtime, спайковое ядро — в KNP. Для бэкенда на хосте сервис доступен по `127.0.0.1:8001`, а в той же сети Compose — по `knp-inference:8001`. Бэкенд общается с ним через общий `httpx.AsyncClient` из `app.state.knp_http_client`:

- **`GET http://127.0.0.1:8001/health`** ->
  ```json
  { "status": "ok", "model_name": "knp_snn", "model_version": "snn-m100-apr2022-hybrid-v2", "ready": true }
  ```
- **`POST http://127.0.0.1:8001/predict`** ->
  - Запрос:
    ```json
    {
      "device_id": "pc2",
      "timestamp": "2026-11-07T09:35:00Z",
      "features": {
        "cpu_temp_c": 88.0,
        "cpu_temp_rel_c": 38.6,
        "cpu_temp_delta_1m": 3.0,
        "cpu_temp_delta_5m": 36.4,
        "cpu_util_pct": 40.0,
        "cpu_util_delta_1m": 2.0,
        "cpu_util_delta_5m": 22.0,
        "mem_used_pct": 32.0,
        "mem_used_delta_1m": 0.0,
        "mem_used_delta_5m": 0.2
      },
      "history_reset": false
    }
    ```
  - Ответ:
    ```json
    {
      "device_id": "pc2",
      "timestamp": "2026-11-07T09:35:00Z",
      "target_timestamp": "2026-11-07T09:36:00Z",
      "pred_cpu_temp_c": 89.5,
      "pred_gpu_temp_c": null,
      "model_name": "knp_snn",
      "model_version": "snn-m100-apr2022-hybrid-v2",
      "inference_ms": 3.8
    }
    ```
- **`POST http://127.0.0.1:8001/reset`** ->
  - Запрос: `{ "device_id": "pc2" }`
  - Ответ: `{ "status": "ok", "device_id": "pc2" }`

**Политика отказоустойчивости (`PredictorRouter`):**

1. Жесткий таймаут запроса к KNP (`knp_timeout_s = 2.0`), чтобы недоступный Docker никогда не замораживал UI и 1-секундный опрос.
2. При сетевой ошибке (`httpx.ConnectError`, `httpx.TimeoutException`), ответе `5xx` или невалидном JSON `PredictorRouter` мгновенно переключается на встроенный `PersistencePredictor` (`pred_cpu_temp_c = record.cpu_temp_c`, `pred_gpu_temp_c = record.gpu_temp_c`, `is_fallback = True`).
3. Чтобы не тратить 2 секунды на каждой минуте при выключенном контейнере, включается мягкий cooldown (`knp_retry_cooldown_s = 10.0`): пока cooldown не истек, сразу работает `PersistencePredictor`, а по истечении выполняется быстрый `GET /health`. При восстановлении KNP сервис автоматически возвращается на `knp_snn` и закрывает инцидент `knp_fallback`.
4. Если пользователь явно выбрал `"model": "persistence"` при старте сессии, запросы к `:8001` не выполняются (удобно для автономной проверки без Docker).

### 4.5 Определение перегрева, калибровка и журнал событий

`AlertService` оборачивает модуль определения перегрева и журнала событий (`OverheatingDetector` + `EventJournal`), правила которого полностью синхронизированы с `metrics.py` v1.2:

1. **Калибровка `3 * sigma` (ранняя спокойная работа):**
   - На парах соседних минут `(t -> t+1)` на этапах `idle`/`normal` (или на отдельной калибровочной записи `calibration_file_id`) накапливаются ошибки прогноза `e(t) = T_real(t) - T_pred(t-1 -> t)`.
   - При `n < 5` пар статус калибровки `"calibrating"`, правило отклонения `3 * sigma` временно отключено (а аппаратные критические пороги и прогноз выше `warn` продолжают работать).
   - При `n >= 5` рассчитывается выборочное стандартное отклонение `sigma` и коридор `deviation_cpu_c = mu + 3.0 * sigma` (для `sigma = 1.17 °C` коридор равен `3.5 °C`).
2. **Оценка состояния на каждой новой минуте (приоритет: `critical` > `warning` > `normal`):**
   - **`critical`** (хотя бы одно условие):
     - `crit_cpu_temp`: измеренная (не forward-filled!) пиковая температура `cpu_temp_max_c` (или `cpu_temp_c`, если `max` отсутствует) `>= cpu_crit_c`;
     - `crit_cpu_throttle`: `cpu_throttle_cnt > 0`;
     - `crit_gpu_temp`: при наличии GPU измеренная `gpu_temp_c >= gpu_crit_c`;
     - `crit_gpu_throttle`: при `gpu_rule == "refined"` (по умолчанию, исключает ложные срабатывания при пробуждении GPU) срабатывает, если `(gpu_throttle_reasons & 0x40) != 0` (HwThermalSlowdown) ИЛИ `((gpu_throttle_reasons & 0x20) != 0 and gpu_temp_c >= gpu_warn_c)` (SwThermalSlowdown только при реальном нагреве).
   - **`warning`** (нет критических, но выполняется хотя бы одно условие):
     - `dev_cpu`: измеренный факт `cpu_temp_c` выше прогноза `predicted_cpu_temp_c` более чем на `deviation_cpu_c` ровно `3` непрерывные минуты подряд;
     - `fc_cpu`: прогноз на `+1` минуту `forecast.pred_cpu_temp_c > cpu_warn_c`;
     - `dev_gpu` / `fc_gpu`: аналогично для GPU при наличии прогноза GPU.
   - **`normal`:** нарушений нет и измерена `cpu_temp_c` (если `cpu_temp_c is None`, возвращается `"unknown"`).
3. **Дедупликация журнала (`EventJournal`):**
   - Для каждой активной причины `(device_id, code)` поддерживается один открытый инцидент со стабильным `id`.
   - Пока причина сохраняется на следующих минутах, инцидент обновляется (`updated_at`, свежий `message` и `metrics_snapshot`), а не дублируется новой строкой в UI.
   - Как только причина исчезает, инцидент переводится в `status = "resolved"` с фиксацией `ended_at` и отправляется по WebSocket (`type: "event"`).

### 4.6 Интеграция со статическим веб-интерфейсом (`frontend/`)

Веб-экран мониторинга спроектирован как набор автономных статических ресурсов без внешних зависимостей и загружается браузером напрямую из локального FastAPI-сервера:

- **Точка входа и ресурсы:** `frontend/index.html` подключает системный стек шрифтов, встроенный SVG-спрайт иконок, `frontend/assets/logo.svg`, таблицы стилей `frontend/styles/tokens.css`, `frontend/styles/global.css`, `frontend/styles/dashboard.css` и корневой ES-модуль `frontend/js/main.js` через `<script type="module" src="./js/main.js"></script>`.
- **Конфигурация адресов (`frontend/js/config.js`):**
  - По умолчанию `getApiBase()` возвращает `""` (тот же origin), поэтому `buildApiUrl('/health')` формирует `/api/v1/health`, а `buildWsUrl('/ws/telemetry')` автоматически вычисляет `ws://${window.location.host}/api/v1/ws/telemetry` (или `wss://` при HTTPS).
  - При автономном предпросмотре через `python3 -m http.server 8080 --directory frontend` адрес бэкенда можно переопределить параметром `?api=http://127.0.0.1:8000` или глобальной переменной `window.__PC_MONITOR_API__`.
- **Полное соответствие API-контракту (`frontend/js/api/`):**
  - `frontend/js/api/client.js` реализует обертки `fetch` над всеми REST-эндпоинтами `/api/v1/*`, разбор ошибок `{ detail }` / `{ detail, traceId }` и скачивание отчетов `GET /api/v1/reports/export`.
  - `frontend/js/api/stream.js` управляет WebSocket-подключением `/api/v1/ws/telemetry`, обменом `ping`/`pong`, экспоненциальным переподключением и автоматическим переходом на SSE `GET /api/v1/stream/telemetry`.
  - `frontend/js/api/mappers.js` выполняет 100% null-safe преобразование `snake_case` DTO в модель представления (корректно обрабатывает ПК без GPU, где все `gpu_*` равны `null`, и делает upsert событий по `id`).
- **Отказоустойчивый автономный демо-режим:** при недоступности `GET /api/v1/health` хранилище `frontend/js/state/store.js` автоматически активирует локальный демо-режим на базе `frontend/js/utils/demoData.js` (сценарии «Норма», «Предупреждение», «Критическое» и переключатель «Без GPU»), а при восстановлении сервера позволяет вернуться в живой режим.

---

## 5. UML-диаграммы архитектуры и поведения (Mermaid)

Все диаграммы ниже приведены в валидном синтаксисе Mermaid v10+ (совместимы с GitHub Markdown и стандартными просмотрщиками).

### 5.1 Компонентная диаграмма архитектуры (`flowchart LR`)

```mermaid
flowchart LR
    subgraph Client["Static Web UI (браузер: HTML5, CSS3, ES Modules)"]
        UI["Дашборд (index.html, styles/*.css, js/components/*)"]
        ApiClient["REST и WS/SSE клиент (js/api/client.js, js/api/stream.js)"]
        UI <--> ApiClient
    end

    subgraph HostBackend["Локальный Python-сервер MVP (FastAPI + uvicorn, 127.0.0.1:8000)"]
        StaticMount["StaticFiles (mount '/' -> frontend/, строго после /api/v1)"]
        Routes["REST и WS/SSE роутеры (/api/v1/*, /api/v1/ws/telemetry)"]
        SessionMgr["SessionManager (оркестратор и конечный автомат)"]
        Broadcaster["StreamBroadcaster (fan-out WS и SSE очередей)"]

        subgraph Sources["Источники 1-секундных данных"]
            LiveSrc["LiveLinuxSource (Probe v0.7.0: sysfs, psutil, NVML, amdgpu)"]
            ReplaySrc["CsvReplaySource (CSV и .meta.json, speed 0.5x-120x)"]
            ImportSvc["ImportService (telemetry_importer: HWiNFO, AIDA64, Glances)"]
        end

        subgraph Processing["Конвейер обработки и анализа"]
            FeatPipe["FeaturePipelineService (realtime_features: 1s -> 1m, T-T_base, deltas)"]
            Predictor["PredictorRouter (KnpInferenceClient и Persistence fallback)"]
            AlertSvc["AlertService (3*sigma, refined GPU rule, EventJournal)"]
        end

        subgraph Storage["Хранилища и отчеты"]
            TelRepo["TelemetryRepository (ring buffers 1s и 1m)"]
            EvtRepo["EventRepository (дедуплицированный журнал)"]
            RecRepo["RecordingRepository (data/recordings и data/uploads)"]
            ReportSvc["ReportService (экспорт JSON и CSV)"]
        end

        Routes <--> SessionMgr
        Routes <--> Broadcaster
        Routes --> ImportSvc
        Routes --> ReportSvc
        Routes --> TelRepo
        Routes --> EvtRepo
        ImportSvc --> RecRepo
        LiveSrc --> SessionMgr
        ReplaySrc --> SessionMgr
        RecRepo --> ReplaySrc
        SessionMgr --> FeatPipe
        FeatPipe --> Predictor
        Predictor --> AlertSvc
        SessionMgr --> TelRepo
        AlertSvc --> EvtRepo
        SessionMgr --> Broadcaster
        TelRepo --> ReportSvc
        EvtRepo --> ReportSvc
    end

    subgraph Hardware["Локальное железо и файлы хоста"]
        Sensors["sysfs/hwmon (coretemp, k10temp), psutil, NVML, amdgpu"]
        StaticDir["Каталог статики (frontend/: HTML, CSS, JS, SVG)"]
        Disk["Локальные файлы CSV и .meta.json"]
    end

    subgraph KnpDocker["Docker-контейнер KNP (127.0.0.1:8001)"]
        KnpApi["HTTP-сервис прогноза KNP (/health, /predict, /reset)"]
        SnnModel["Спайковая сеть SNN (Kaspersky Neuromorphic Platform)"]
        KnpApi <--> SnnModel
    end

    UI <-->|"HTTP GET / (same-origin)"| StaticMount
    StaticDir -->|"чтение файлов"| StaticMount
    ApiClient <-->|"HTTP /api/v1/* + WS/SSE"| Routes
    Sensors -->|"in-memory poll 1s"| LiveSrc
    Disk <--> RecRepo
    Predictor <-->|"HTTP JSON (timeout 2s)"| KnpApi
```

### 5.2 Диаграмма классов ядра бэкенда (`classDiagram`)

```mermaid
classDiagram
    class FastAPIApp {
        +Config config
        +APIRouter api_router
        +StaticFiles frontend_static
        +create_app() FastAPI
    }

    class TelemetrySource {
        <<abstract>>
        +str source_mode
        +open() void
        +next_sample() dict
        +close() void
        +device_info() DeviceInfoOut
        +hardware_thresholds() ThresholdsOut
        +progress() ProgressOut
    }

    class LiveLinuxSource {
        -Probe probe
        -str device_id
        -str gpu_backend
        +open() void
        +next_sample() dict
        +close() void
    }

    class CsvReplaySource {
        -Path csv_path
        -Path meta_path
        -float speed
        -bool loop
        -Event pause_event
        +set_speed(float speed) void
        +pause() void
        +resume() void
        +next_sample() dict
    }

    class ImportedLogSource {
        -ConversionReport conversion_report
        +source_tool() str
    }

    TelemetrySource <|-- LiveLinuxSource
    TelemetrySource <|-- CsvReplaySource
    CsvReplaySource <|-- ImportedLogSource

    class Predictor {
        <<interface>>
        +str model_name
        +predict(MinuteFeatureRecord record) ForecastOut
        +reset(str device_id) void
        +health() dict
    }

    class KnpInferenceClient {
        -AsyncClient http_client
        -str base_url
        -float timeout_s
        +predict(MinuteFeatureRecord record) ForecastOut
        +reset(str device_id) void
        +health() dict
    }

    class PersistencePredictor {
        +str model_name
        +predict(MinuteFeatureRecord record) ForecastOut
        +reset(str device_id) void
        +health() dict
    }

    class PredictorRouter {
        -KnpInferenceClient knp_client
        -PersistencePredictor fallback
        -str preferred_model
        -bool knp_connected
        -float retry_after_ts
        +predict(MinuteFeatureRecord record) ForecastOut
        +reset(str device_id) void
        +check_knp_health() bool
    }

    Predictor <|.. KnpInferenceClient
    Predictor <|.. PersistencePredictor
    PredictorRouter o-- KnpInferenceClient
    PredictorRouter o-- PersistencePredictor

    class FeaturePipelineService {
        -MinuteFeatureProcessor processor
        +push(dict sample) list
        +advance_clock(str device_id, datetime now) list
        +flush(str device_id) list
        +calibrate_from_csv(Path path, str device_id) DeviceBaseline
        +set_baseline(str device_id, DeviceBaseline baseline) void
        +reset_all() void
    }

    class AlertService {
        -ThresholdsOut thresholds
        -CalibrationOut calibration
        -EventRepository event_repo
        +evaluate_minute(MinuteFeatureRecord record, ForecastOut forecast) HealthAssessmentOut
        +update_thresholds(ThresholdsUpdateRequest patch) ThresholdsOut
        +calibrate_residuals(list records, list preds) CalibrationOut
        +reset() void
    }

    class StreamBroadcaster {
        -set ws_clients
        -set sse_queues
        +subscribe_ws(WebSocket ws) void
        +unsubscribe_ws(WebSocket ws) void
        +subscribe_sse() Queue
        +publish(StreamEventType event_type, dict payload) void
    }

    class TelemetryRepository {
        -deque ticks_buf
        -deque minutes_buf
        -ForecastOut latest_forecast
        +add_tick(TelemetryTickOut tick) void
        +add_minute(TelemetryMinuteOut point) void
        +get_history(str resolution, int limit, datetime since) list
        +clear() void
    }

    class EventRepository {
        -list events
        -dict active_index
        +upsert_active(AlertEventOut event) AlertEventOut
        +resolve(str device_id, str code, str ended_at) AlertEventOut
        +list_events(str severity, bool active_only, int limit, int offset) tuple
        +clear() void
    }

    class ImportService {
        -TelemetryPipeline pipeline
        -RecordingRepository recording_repo
        +import_upload(Path file_path, dict params) UploadConversionResponse
    }

    class SessionManager {
        -SessionStateEnum state
        -TelemetrySource active_source
        -Task worker_task
        -FeaturePipelineService features
        -PredictorRouter predictor
        -AlertService alerts
        -TelemetryRepository telemetry_repo
        -EventRepository event_repo
        -StreamBroadcaster broadcaster
        +start_live(StartLiveRequest req) SessionStateOut
        +start_replay(StartReplayRequest req) SessionStateOut
        +pause() SessionStateOut
        +resume() SessionStateOut
        +stop() SessionStateOut
        +reset() SessionStateOut
        +set_speed(float speed) SessionStateOut
        +get_state() SessionStateOut
        +shutdown() void
    }

    FastAPIApp --> SessionManager
    FastAPIApp --> ImportService
    SessionManager --> TelemetrySource
    SessionManager --> FeaturePipelineService
    SessionManager --> PredictorRouter
    SessionManager --> AlertService
    SessionManager --> TelemetryRepository
    SessionManager --> EventRepository
    SessionManager --> StreamBroadcaster
    AlertService --> EventRepository
```

### 5.3 Диаграмма последовательности загрузки статики, тика и минутного цикла (`sequenceDiagram`)

```mermaid
sequenceDiagram
    autonumber
    participant UI as Static Web UI (HTML/CSS/ES Modules)
    participant Static as FastAPI StaticFiles (mount /)
    participant Bus as StreamBroadcaster
    participant Mgr as SessionManager
    participant Src as TelemetrySource 1s
    participant FeatPipe as FeaturePipelineService
    participant KNP as KnpInferenceClient port 8001
    participant Base as PersistencePredictor
    participant AlertSvc as AlertService
    participant Repo as Telemetry and Event Repo

    UI->>Static: GET / (index.html, styles/*.css, js/main.js)
    Static-->>UI: 200 OK (same-origin 127.0.0.1:8000)
    UI->>Bus: WS /api/v1/ws/telemetry?include_history=true
    Bus-->>UI: WS envelope type=snapshot (session + history + events)

    loop Каждую секунду (или шаг replay / speed)
        Mgr->>Src: next_sample()
        Src-->>Mgr: sample (1s Unified dict)
        Mgr->>Repo: add_tick(sample)
        Mgr->>Bus: publish("tick", tick + progress)
        Bus-->>UI: WS envelope type=tick

        Mgr->>FeatPipe: push(sample)
        alt Минута еще накапливается
            FeatPipe-->>Mgr: [] (пустой список)
        else UTC-минута завершена (выпущена MinuteFeatureRecord)
            FeatPipe-->>Mgr: [minute_record]

            opt minute_record.history_reset == true
                Mgr->>KNP: POST /reset (device_id)
                Mgr->>AlertSvc: reset_run_counters(device_id)
                Mgr->>Bus: publish("event", history_reset)
            end

            Mgr->>KNP: POST /predict (model_dict)
            alt KNP Docker онлайн и ответил за <= 2s
                KNP-->>Mgr: 200 OK (pred_cpu_temp_c, model_version)
            else Таймаут / ConnectionError / 5xx
                KNP-->>Mgr: ошибка связи
                Mgr->>Base: predict(minute_record)
                Base-->>Mgr: ForecastOut (T(t+1)=T(t), is_fallback=true)
                Mgr->>Repo: upsert_active("knp_fallback")
                Mgr->>Bus: publish("event", knp_fallback)
            end

            Mgr->>AlertSvc: evaluate_minute(minute_record, forecast)
            AlertSvc->>Repo: upsert_active / resolve инцидентов
            AlertSvc-->>Mgr: HealthAssessmentOut + измененные AlertEventOut

            Mgr->>Repo: add_minute(TelemetryMinuteOut) + set_forecast(forecast)
            Mgr->>Bus: publish("minute", point + forecast + health + calibration)
            Bus-->>UI: WS envelope type=minute

            opt Открыт, обновлен или закрыт инцидент
                Mgr->>Bus: publish("event", alert_event)
                Bus-->>UI: WS envelope type=event
            end
        end
    end
```

### 5.4 Диаграмма состояний сессии мониторинга (`stateDiagram-v2`)

```mermaid
stateDiagram-v2
    [*] --> IDLE: Старт сервера (lifespan)

    IDLE --> RUNNING: POST /session/start-live
    IDLE --> RUNNING: POST /session/start-replay
    IDLE --> RUNNING: POST /session/upload (auto_start=true)

    RUNNING --> PAUSED: POST /session/pause
    PAUSED --> RUNNING: POST /session/resume

    RUNNING --> IDLE: POST /session/stop или /reset
    PAUSED --> IDLE: POST /session/stop или /reset

    RUNNING --> COMPLETED: Конец CSV файла (EOF, loop=false)
    RUNNING --> ERROR: Фатальная ошибка источника или датчиков

    COMPLETED --> RUNNING: POST /session/start-live или /start-replay
    COMPLETED --> IDLE: POST /session/reset

    ERROR --> RUNNING: POST /session/start-live или /start-replay
    ERROR --> IDLE: POST /session/reset
```

---

## 6. Пошаговое руководство по реализации и тестированию для Николая

### 6.1 Рекомендуемый порядок разработки (по модулям / PR)

Чтобы быстро получить рабочий сквозной сервер с раздачей готового статического интерфейса и не блокировать интеграцию с KNP-сервисом прогноза, рекомендуется реализовать бэкенд в 7 последовательных шагов:

1. **Шаг 1 - Каркас приложения, конфигурация и раздача статики (`core/`, `exceptions/`, `middlewares/`, `main.py`):**
   - Реализовать `Config(BaseSettings)` (включая `FRONTEND_DIR` и `SERVE_FRONTEND`), `setup_logging`, `AppError`/`init_exception_handlers` (с `traceId` для 5xx), `LogRequestsMiddleware` и `lifespan`.
   - Поднять `GET /api/v1/health`, `GET /api/v1/models`, `GET /api/v1/system/info` (с безопасным вызовом `Probe` и корректной деградацией при отсутствии GPU).
   - Подключить `StaticFiles(directory=str(config.frontend_dir), html=True)` на `"/"` строго после `/api/v1` и убедиться, что `http://127.0.0.1:8000/` открывает `frontend/index.html` с корректными MIME-типами для всех ES-модулей.
2. **Шаг 2 - Хранилища и базовые схемы (`schemas/`, `repositories/`):**
   - Описать Pydantic v2 модели из раздела 3.2.
   - Реализовать `TelemetryRepository` (кольцевые буферы, например `maxlen=3600` для тиков и `maxlen=1440` для минут), `EventRepository` (с дедупликацией по `(device_id, code)`) и `RecordingRepository` (сканирование `data/recordings` и `data/uploads`).
3. **Шаг 3 - Источники данных (`services/sources/` и `import_service.py`):**
   - Реализовать `TelemetrySource` ABC, `CsvReplaySource` (на нем проще всего сразу прогнать весь конвейер) и `LiveLinuxSource` поверх `Probe` из `linux_record.py` v0.7.0.
   - Подключить `ImportService` поверх `telemetry_importer` и роут `POST /api/v1/session/upload`.
4. **Шаг 4 - Конвейер признаков и прогноза (`feature_pipeline_service.py`, `predictor_service.py`):**
   - Обернуть `MinuteFeatureProcessor` (`realtime_features`) и калибровку `fit_baseline_from_csv`.
   - Реализовать `KnpInferenceClient` (HTTP-вызовы `:8001/health`, `/predict`, `/reset`), `PersistencePredictor` и `PredictorRouter` с таймаутом 2 с и автоматическим fallback.
5. **Шаг 5 - Детектор перегрева, пороги и экспорт отчетов (`alert_service.py`, `report_service.py`):**
   - Подключить модуль определения перегрева и журнала событий (правила `metrics.py` v1.2 с `gpu_rule="refined"` и `3*sigma` калибровкой).
   - Поднять `GET /api/v1/events`, `GET/PATCH /api/v1/thresholds`, `GET /api/v1/reports/export?format=json|csv`.
6. **Шаг 6 - Оркестратор сессии и стриминг (`session_manager.py`, `stream_broadcaster.py`, `session_routes.py`, `stream_routes.py`):**
   - Реализовать конечный автомат `IDLE / RUNNING / PAUSED / COMPLETED / ERROR`, фоновую `asyncio.Task` чтения тиков, обработку `pause`/`resume`/`speed`/`stop`/`reset`.
   - Подключить `WS /api/v1/ws/telemetry` (отправка `snapshot` при подключении, рассылка `tick`/`minute`/`event`/`status`/`error`, обработка `ping`/`pong`) и резервный `GET /api/v1/stream/telemetry`.
7. **Шаг 7 - Сквозная офлайн-проверка в браузере и с Docker KNP:**
   - Запустить одной командой `uvicorn app.main:app --host 127.0.0.1 --port 8000` и открыть `http://127.0.0.1:8000/` без подключения к интернету.
   - Прогнать демо-запись `pc2_20261107_100734.csv` (ускорение `30x` и `60x`), живые датчики без `root`, режим `--gpu-backend none` (ПК без GPU), загрузку лога HWiNFO64/AIDA64 и отключение контейнера KNP на лету.

### 6.2 Установка зависимостей и запуск `uvicorn`

Минимальный состав `backend/requirements.txt`:

```text
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
pydantic>=2.9.0
pydantic-settings>=2.6.0
httpx>=0.27.0
python-multipart>=0.0.12
psutil>=6.0.0
```
Опционально для видеокарт NVIDIA: `nvidia-ml-py>=12.560.0` (устанавливается отдельно, без него сервер работает в режиме AMD или CPU-only). Класс `StaticFiles` уже входит в состав `fastapi`/`starlette`, поэтому дополнительных пакетов для раздачи `frontend/` не требуется.

Команды развертывания и локального запуска из корня репозитория `pc-health-snn-monitor/`:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate

# Установка зависимостей бэкенда и локальных модулей монорепозитория
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e ../packages/telemetry_importer
pip install -e ../packages/realtime_features

# Создание локального .env (при необходимости)
cp .env.example .env

# Запуск единого автономного сервера MVP (API + WebSocket + статический frontend/)
# Строго 1 воркер для консистентности in-memory состояния сессии
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

После запуска одной команды все доступно локально и без интернета:
- веб-интерфейс дашборда: `http://127.0.0.1:8000/` (отдается напрямую из `frontend/`);
- интерактивная OpenAPI-документация: `http://127.0.0.1:8000/docs`;
- проверка здоровья API: `curl -s http://127.0.0.1:8000/api/v1/health | python3 -m json.tool`;
- при запущенном локальном Docker-контейнере KNP на `127.0.0.1:8001` сервер автоматически обнаружит модель `knp_snn`, а при остановленном контейнере бесшовно перейдет на `persistence`.

Для изолированного предпросмотра веб-интерфейса без запуска FastAPI (в автономном демо-режиме) достаточно встроенного модуля Python:

```bash
python3 -m http.server 8080 --directory frontend
```

### 6.3 План автоматического тестирования (`pytest`)

Конфигурация `backend/pytest.ini`:
```ini
[pytest]
testpaths = tests
asyncio_mode = auto
filterwarnings =
    ignore::DeprecationWarning:pydantic.*
```

Обязательный набор тестов перед сдачей локального сервера:

| Тестовый файл | Проверяемые сценарии |
|---|---|
| `tests/test_static_frontend.py` | Раздача `GET /` (`200 OK`, `text/html`), `GET /js/main.js` и `GET /js/api/client.js` (`200 OK`, JavaScript MIME-тип), `GET /styles/tokens.css` (`text/css`), `GET /assets/logo.svg` (`image/svg+xml`); проверка, что `/api/v1/health` и `WS /api/v1/ws/telemetry` не перекрываются статическим маунтом `/`, а несуществующий `/api/v1/unknown` возвращает JSON `404` |
| `tests/test_health_and_system.py` | Ответ `GET /api/v1/health` при онлайн и офлайн KNP; `GET /api/v1/system/info` с `FakeProbe` для NVIDIA, AMD и CPU-only (`gpu: null`, отсутствие `NaN`); `GET /api/v1/models` |
| `tests/test_session_lifecycle.py` | Полный цикл `start-replay` -> `state` -> `pause` -> `resume` -> `PATCH /speed` -> `stop` -> `reset`; проверка кодов `409 Conflict` при невалидных переходах (`pause` в `IDLE`, повторный `start` в `RUNNING`); переход в `COMPLETED` по EOF |
| `tests/test_upload_and_import.py` | `POST /api/v1/session/upload` с примерами из `packages/telemetry_importer/examples/raw/` (HWiNFO64, AIDA64, Glances + NVIDIA-SMI) и Unified CSV; возврат `422` с массивом `issues` на битом файле; запуск воспроизведения при `auto_start=true` |
| `tests/test_pipeline_and_fallback.py` | Прогон реальной записи `pc2` через `SessionManager` -> проверка совпадения минутных признаков с `realtime_features`; мок `httpx.MockTransport` для KNP `:8001`: успешный прогноз `knp_snn`, симуляция `ConnectError`/`TimeoutException` -> переход на `persistence` (`is_fallback=true`) и событие `knp_fallback`, последующее авто-восстановление |
| `tests/test_alerts_and_thresholds.py` | Калибровка `3*sigma` (статус `calibrating` до 5 пар и `calibrated` после); срабатывание `dev_cpu` ровно на 3-й минуте; проверка `gpu_rule="refined"` (бит `0x20` при 50 °C НЕ вызывает `critical`, при `>= gpu_warn_c` вызывает); дедупликация инцидентов в `GET /api/v1/events`; `GET`/`PATCH /api/v1/thresholds` |
| `tests/test_reports_export.py` | Скачивание `GET /api/v1/reports/export?format=json` (валидная схема, отсутствие `NaN`) и `format=csv` (заголовки, UTF-8, `Content-Disposition: attachment`) |
| `tests/test_ws_and_sse_stream.py` | Подключение к `WS /api/v1/ws/telemetry` через `TestClient.websocket_connect`: мгновенный `snapshot`, получение `tick`, `minute`, `event`, `status`, ответ `pong` на `ping`; проверка SSE-фреймов на `GET /api/v1/stream/telemetry` |

Запуск всего набора тестов:
```bash
cd backend
pytest -v
```
