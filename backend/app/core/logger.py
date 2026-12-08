from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .constants import (
    DEFAULT_LOG_BACKUP_COUNT,
    DEFAULT_LOG_LEVEL,
    DEFAULT_LOG_MAX_BYTES,
    LOGS_DIR,
)

_LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
_LOG_FILENAME: str = "app.log"
_NOISY_LOGGERS: tuple[str, ...] = ("httpx", "httpcore", "urllib3", "uvicorn.access")


def setup_logging(
    level: str | int = DEFAULT_LOG_LEVEL,
    logs_dir: Path | None = None,
) -> logging.Logger:
    """Configure root logging with stdout and rotating UTF-8 file handlers."""
    target_dir = logs_dir or LOGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    resolved_level = level.upper() if isinstance(level, str) else level
    root_logger.setLevel(resolved_level)

    for existing in list(root_logger.handlers):
        root_logger.removeHandler(existing)
        existing.close()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)
    handlers: tuple[logging.Handler, ...] = (
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            target_dir / _LOG_FILENAME,
            maxBytes=DEFAULT_LOG_MAX_BYTES,
            backupCount=DEFAULT_LOG_BACKUP_COUNT,
            encoding="utf-8",
        ),
    )
    for handler in handlers:
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    for noisy_name in _NOISY_LOGGERS:
        logging.getLogger(noisy_name).setLevel(logging.WARNING)

    return root_logger
