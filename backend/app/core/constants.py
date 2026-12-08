from __future__ import annotations

import csv
from pathlib import Path

BACKEND_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = BACKEND_DIR.parent
DATA_DIR: Path = BACKEND_DIR / "data"
DEMO_DIR: Path = REPO_ROOT / "data" / "demo"
RECORDINGS_DIR: Path = DATA_DIR / "recordings"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
FRONTEND_DIR: Path = REPO_ROOT / "frontend"
LOGS_DIR: Path = BACKEND_DIR / "logs"
LEGACY_DEMO_CSV: Path = (
    REPO_ROOT
    / "packages"
    / "realtime_features"
    / "examples"
    / "pc2_20261107_100734.csv"
)

APP_TITLE: str = "PC Health SNN Monitor"
APP_VERSION: str = "0.1.0"
API_PREFIX: str = "/api/v1"
SCHEMA_VERSION: str = "1.0"
PERSISTENCE_MODEL_VERSION: str = "1.0"
UPLOAD_ENDPOINT_PATH: str = f"{API_PREFIX}/session/upload"
LOCAL_CORS_ORIGIN_REGEX: str = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

KNP_HEALTH_PATH: str = "/health"
KNP_PREDICT_PATH: str = "/predict"
KNP_RESET_PATH: str = "/reset"
KNP_HEALTH_PROBE_TIMEOUT_S: float = 1.5
SIDECAR_SUFFIX: str = ".meta.json"

DEFAULT_APP_HOST: str = "127.0.0.1"
DEFAULT_APP_PORT: int = 8000
DEFAULT_LOG_LEVEL: str = "INFO"
DEFAULT_KNP_BASE_URL: str = "http://127.0.0.1:8001"
DEFAULT_TIMEZONE: str = "Asia/Yekaterinburg"
DEFAULT_MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8080",
    "http://127.0.0.1:8080",
)

DEFAULT_DEVICE_ID: str = "pc1"
DEVICE_ID_PATTERN: str = r"^pc\d+$"
HARDWARE_THRESHOLD_KEYS: tuple[str, ...] = (
    "cpu_warn_c",
    "cpu_crit_c",
    "gpu_warn_c",
    "gpu_crit_c",
    "gpu_power_limit_w",
)
DEFAULT_CPU_WARN_C: float = 82.0
DEFAULT_CPU_CRIT_C: float = 92.0
DEFAULT_DEVIATION_SIGMA_K: float = 3.0
DEFAULT_CONSECUTIVE_MINUTES: int = 3
CALIBRATION_MIN_PAIRS: int = 5
GPU_HW_THERMAL_BIT: int = 0x40
GPU_SW_THERMAL_BIT: int = 0x20
GPU_ANY_THERMAL_MASK: int = 0x60
CALM_STAGES: frozenset[str] = frozenset({"", "idle", "normal"})
SUPPORTED_STEP_SECONDS: tuple[int, ...] = (1, 60)
MINUTE_STEP_SECONDS: int = 60
MIN_SAMPLES_PER_MIN_1S: int = 30
MIN_SAMPLES_PER_MIN_60S: int = 1

TICK_RING_BUFFER_SIZE: int = 3600
MINUTE_RING_BUFFER_SIZE: int = 1440
WS_QUEUE_MAXSIZE: int = 256
SSE_KEEPALIVE_INTERVAL_S: float = 15.0
MIN_REPLAY_SPEED: float = 0.5
MAX_REPLAY_SPEED: float = 120.0
DEFAULT_REPLAY_SPEED: float = 10.0
DEFAULT_HISTORY_LIMIT: int = 60
MAX_HISTORY_LIMIT: int = 1440
DEFAULT_EVENTS_LIMIT: int = 100
MAX_EVENTS_LIMIT: int = 500
DEFAULT_STREAM_REPLAY_MINUTES: int = 30
KNP_DEFAULT_TIMEOUT_S: float = 2.0
KNP_RETRY_COOLDOWN_S: float = 10.0
LIVE_POLL_INTERVAL_S: float = 1.0
LIVE_CLOCK_FLUSH_INTERVAL_S: float = 5.0
MULTIPART_OVERHEAD_BYTES: int = 64 * 1024
UPLOAD_CHUNK_SIZE_BYTES: int = 1024 * 1024
ARCHIVE_CHUNK_SIZE_BYTES: int = 65536
HEADER_PROBE_ROWS: int = 512
DEFAULT_LOG_MAX_BYTES: int = 2_000_000
DEFAULT_LOG_BACKUP_COUNT: int = 2

ID_HEX_LENGTH: int = 12
MS_PER_SECOND: float = 1000.0
UPTIME_PRECISION: int = 3
LATENCY_PRECISION: int = 2
PERCENT_SCALE: float = 100.0
PERCENT_PRECISION: int = 2

SESSION_ID_PREFIX: str = "sess_"
EVENT_ID_PREFIX: str = "evt_"
UPLOAD_ID_PREFIX: str = "upl_"
RECORDING_ID_PREFIX: str = "rec_"
DEMO_RECORDING_ID: str = "rec_pc2_demo_20261207"
LEGACY_DEMO_RECORDING_ID: str = "rec_pc2_demo_20261107"

RECORDING_PARSE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    csv.Error,
    OverflowError,
)
