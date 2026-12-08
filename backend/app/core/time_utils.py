from __future__ import annotations

from datetime import UTC, datetime, timedelta

_UTC_ISO_FORMAT: str = "%Y-%m-%dT%H:%M:%SZ"
_ONE_MINUTE: timedelta = timedelta(minutes=1)


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_utc_iso(dt: datetime) -> str:
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.strftime(_UTC_ISO_FORMAT)


def utc_now_iso() -> str:
    return format_utc_iso(utc_now())


def parse_utc_iso(value: str) -> datetime:
    text = value.strip()
    if not text:
        raise ValueError("Timestamp string must not be empty")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def parse_epoch_seconds(value: str) -> float:
    return parse_utc_iso(value).timestamp()


def is_consecutive_minute(prev_iso: str | None, current_iso: str) -> bool:
    if not prev_iso or not current_iso:
        return False
    return parse_utc_iso(current_iso) - parse_utc_iso(prev_iso) == _ONE_MINUTE
