from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .constants import (
    BACKEND_DIR,
    DEFAULT_APP_HOST,
    DEFAULT_APP_PORT,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_KNP_BASE_URL,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_TIMEZONE,
    DEMO_DIR,
    FRONTEND_DIR,
    KNP_DEFAULT_TIMEOUT_S,
    KNP_RETRY_COOLDOWN_S,
    LOGS_DIR,
    RECORDINGS_DIR,
    SSE_KEEPALIVE_INTERVAL_S,
    UPLOADS_DIR,
    WS_QUEUE_MAXSIZE,
)


def _parse_cors_origins(value: Any) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("CORS_ORIGINS JSON value must be a list of strings")
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in text.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise ValueError("Invalid CORS_ORIGINS value")


class Config(BaseSettings):
    """Application runtime configuration loaded from environment and backend/.env."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        extra="ignore",
        populate_by_name=True,
    )

    app_host: str = DEFAULT_APP_HOST
    app_port: int = Field(default=DEFAULT_APP_PORT, ge=1, le=65535)
    log_level: str = DEFAULT_LOG_LEVEL

    knp_base_url: str = Field(
        default=DEFAULT_KNP_BASE_URL,
        validation_alias=AliasChoices(
            "KNP_BASE_URL",
            "KNP_SERVICE_URL",
            "knp_base_url",
        ),
    )
    knp_timeout_s: float = Field(default=KNP_DEFAULT_TIMEOUT_S, gt=0)
    knp_retry_cooldown_s: float = Field(default=KNP_RETRY_COOLDOWN_S, ge=0)

    max_upload_bytes: int = Field(default=DEFAULT_MAX_UPLOAD_BYTES, gt=0)
    default_timezone: str = DEFAULT_TIMEZONE

    demo_dir: Path = DEMO_DIR
    recordings_dir: Path = RECORDINGS_DIR
    uploads_dir: Path = UPLOADS_DIR
    frontend_dir: Path = FRONTEND_DIR
    logs_dir: Path = LOGS_DIR
    serve_frontend: bool = True

    ws_queue_maxsize: int = Field(default=WS_QUEUE_MAXSIZE, ge=1)
    sse_keepalive_s: float = Field(default=SSE_KEEPALIVE_INTERVAL_S, gt=0)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_CORS_ORIGINS),
    )

    @field_validator("knp_base_url", mode="before")
    @classmethod
    def _normalize_knp_base_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("KNP_BASE_URL must be a non-empty URL string")
        return value.strip().rstrip("/")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _normalize_cors_origins(cls, value: Any) -> list[str]:
        return _parse_cors_origins(value)


@lru_cache
def get_config() -> Config:
    return Config()
