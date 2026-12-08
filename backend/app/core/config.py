from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .constants import BASE_DIR, DATA_DIR, FRONTEND_DIR


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")
    host: str = "127.0.0.1"
    port: int = 8000
    serve_frontend: bool = True
    frontend_dir: Path = FRONTEND_DIR
    data_dir: Path = DATA_DIR
    uploads_dir: Path | None = None
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    knp_base_url: str = "http://127.0.0.1:8001"
    knp_timeout_s: float = Field(default=2, gt=0)
    default_timezone: str = "Asia/Yekaterinburg"
    cors_origins: list[str] = ["http://localhost:8080", "http://127.0.0.1:8080"]
    log_level: str = "INFO"


@lru_cache
def get_config():
    return Config()
