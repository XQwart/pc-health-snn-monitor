from __future__ import annotations

import os
import tempfile
from collections import deque
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from ..core.constants import (
    ARCHIVE_CHUNK_SIZE_BYTES,
    DEFAULT_HISTORY_LIMIT,
    MINUTE_RING_BUFFER_SIZE,
    TICK_RING_BUFFER_SIZE,
)
from ..core.time_utils import parse_utc_iso
from ..schemas.common_schemas import TelemetryResolution
from ..schemas.event_schemas import AlertCode
from ..schemas.telemetry_schemas import (
    ForecastOut,
    TelemetryMinuteOut,
    TelemetryTickOut,
)

_ARCHIVE_PREFIX = "pc_health_minutes_"
_ARCHIVE_SUFFIX = ".jsonl"
_THROTTLE_REASONS = frozenset(
    {AlertCode.CRIT_CPU_THROTTLE.value, AlertCode.CRIT_GPU_THROTTLE.value}
)


def _max_optional(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    if current is None or candidate > current:
        return candidate
    return current


def _parse_since_cutoff(since: str | datetime) -> datetime:
    if isinstance(since, str):
        return parse_utc_iso(since)
    if since.tzinfo is None:
        raise ValueError("Параметр since должен содержать часовой пояс UTC.")
    return since.astimezone(UTC)


def _is_throttle_minute(minute: TelemetryMinuteOut) -> bool:
    if minute.cpu_throttle_cnt is not None and minute.cpu_throttle_cnt > 0:
        return True
    return any(reason in _THROTTLE_REASONS for reason in minute.reasons)


class TelemetryRepository:
    """Ring buffers and append-only JSONL archive for ticks, minutes, and forecasts."""

    _ticks: deque[TelemetryTickOut]
    _minutes: deque[TelemetryMinuteOut]
    _latest_forecast: ForecastOut | None
    _minutes_total: int
    _max_cpu_temp_c: float | None
    _max_cpu_temp_max_c: float | None
    _max_gpu_temp_c: float | None
    _throttle_minutes_count: int
    _archive_path: Path | None
    _archive_size: int
    _active_readers: dict[Path, int]
    _retired_archives: set[Path]
    _lock: Lock

    def __init__(self) -> None:
        self._ticks = deque(maxlen=TICK_RING_BUFFER_SIZE)
        self._minutes = deque(maxlen=MINUTE_RING_BUFFER_SIZE)
        self._latest_forecast = None
        self._minutes_total = 0
        self._max_cpu_temp_c = None
        self._max_cpu_temp_max_c = None
        self._max_gpu_temp_c = None
        self._throttle_minutes_count = 0
        self._archive_path = None
        self._archive_size = 0
        self._active_readers = {}
        self._retired_archives = set()
        self._lock = Lock()

    @property
    def latest_tick(self) -> TelemetryTickOut | None:
        with self._lock:
            return self._ticks[-1] if self._ticks else None

    @property
    def latest_minute(self) -> TelemetryMinuteOut | None:
        with self._lock:
            return self._minutes[-1] if self._minutes else None

    @property
    def latest_forecast(self) -> ForecastOut | None:
        with self._lock:
            return self._latest_forecast

    @property
    def max_cpu_temp_c(self) -> float | None:
        with self._lock:
            return self._max_cpu_temp_c

    @property
    def max_cpu_temp_max_c(self) -> float | None:
        with self._lock:
            return self._max_cpu_temp_max_c

    @property
    def max_gpu_temp_c(self) -> float | None:
        with self._lock:
            return self._max_gpu_temp_c

    @property
    def throttle_minutes_count(self) -> int:
        with self._lock:
            return self._throttle_minutes_count

    @property
    def minutes_total(self) -> int:
        with self._lock:
            return self._minutes_total

    def add_tick(
        self, tick: TelemetryTickOut | Mapping[str, Any]
    ) -> TelemetryTickOut:
        point = (
            tick
            if isinstance(tick, TelemetryTickOut)
            else TelemetryTickOut.model_validate(tick)
        )
        with self._lock:
            self._ticks.append(point)
        return point

    def add_minute(
        self, minute: TelemetryMinuteOut | Mapping[str, Any]
    ) -> TelemetryMinuteOut:
        point = (
            minute
            if isinstance(minute, TelemetryMinuteOut)
            else TelemetryMinuteOut.model_validate(minute)
        )
        encoded_line = (point.model_dump_json() + "\n").encode("utf-8")

        with self._lock:
            archive_path = self._ensure_archive_path_unlocked()
            with archive_path.open("ab") as handle:
                handle.write(encoded_line)
            self._archive_size += len(encoded_line)

            self._minutes.append(point)
            self._minutes_total += 1
            self._max_cpu_temp_c = _max_optional(
                self._max_cpu_temp_c, point.cpu_temp_c
            )
            self._max_cpu_temp_max_c = _max_optional(
                self._max_cpu_temp_max_c, point.cpu_temp_max_c
            )
            self._max_gpu_temp_c = _max_optional(
                self._max_gpu_temp_c, point.gpu_temp_c
            )
            if _is_throttle_minute(point):
                self._throttle_minutes_count += 1

        return point

    def set_forecast(
        self, forecast: ForecastOut | Mapping[str, Any] | None
    ) -> ForecastOut | None:
        validated = (
            None
            if forecast is None
            else (
                forecast
                if isinstance(forecast, ForecastOut)
                else ForecastOut.model_validate(forecast)
            )
        )
        with self._lock:
            self._latest_forecast = validated
        return validated

    def get_history(
        self,
        resolution: TelemetryResolution = "minute",
        limit: int = DEFAULT_HISTORY_LIMIT,
        since: str | datetime | None = None,
    ) -> tuple[list[TelemetryMinuteOut] | list[TelemetryTickOut], int]:
        """Return history points strictly after `since` and total matching count."""
        cutoff = _parse_since_cutoff(since) if since is not None else None
        with self._lock:
            points: list[Any] = list(
                self._ticks if resolution == "second" else self._minutes
            )

        if cutoff is not None:
            points = [
                point for point in points if parse_utc_iso(point.timestamp) > cutoff
            ]

        total = len(points)
        if limit <= 0:
            return [], total
        return points[-limit:], total

    def iter_archived_minutes_json(self) -> Iterator[str]:
        """Yield archived minute JSON strings up to the snapshot byte offset."""
        with self._lock:
            path = self._archive_path
            byte_limit = self._archive_size
            if path is None or byte_limit == 0:
                return (line for line in ())
            self._active_readers[path] = self._active_readers.get(path, 0) + 1

        return self._stream_jsonl_lines(path, byte_limit)

    def summary_stats(self) -> dict[str, int | float | None]:
        with self._lock:
            return {
                "minutes_total": self._minutes_total,
                "max_cpu_temp_c": self._max_cpu_temp_c,
                "max_cpu_temp_max_c": self._max_cpu_temp_max_c,
                "max_gpu_temp_c": self._max_gpu_temp_c,
                "throttle_minutes_count": self._throttle_minutes_count,
            }

    def clear(self) -> None:
        with self._lock:
            self._ticks.clear()
            self._minutes.clear()
            self._latest_forecast = None
            self._minutes_total = 0
            self._max_cpu_temp_c = None
            self._max_cpu_temp_max_c = None
            self._max_gpu_temp_c = None
            self._throttle_minutes_count = 0
            self._retire_current_archive_unlocked()

    def close(self) -> None:
        with self._lock:
            self._retire_current_archive_unlocked()
            removable = [
                path
                for path in self._retired_archives
                if self._active_readers.get(path, 0) == 0
            ]
            for path in removable:
                self._retired_archives.discard(path)
                path.unlink(missing_ok=True)

    def _ensure_archive_path_unlocked(self) -> Path:
        if self._archive_path is None:
            fd, raw_path = tempfile.mkstemp(
                prefix=_ARCHIVE_PREFIX, suffix=_ARCHIVE_SUFFIX
            )
            os.close(fd)
            self._archive_path = Path(raw_path)
            self._archive_size = 0
        return self._archive_path

    def _retire_current_archive_unlocked(self) -> None:
        if self._archive_path is None:
            return
        old_path = self._archive_path
        self._archive_path = None
        self._archive_size = 0
        if self._active_readers.get(old_path, 0) > 0:
            self._retired_archives.add(old_path)
        else:
            old_path.unlink(missing_ok=True)

    def _release_reader(self, path: Path) -> None:
        with self._lock:
            remaining = self._active_readers.get(path, 0) - 1
            if remaining > 0:
                self._active_readers[path] = remaining
                return
            self._active_readers.pop(path, None)
            if path in self._retired_archives:
                self._retired_archives.discard(path)
                path.unlink(missing_ok=True)

    def _stream_jsonl_lines(self, path: Path, byte_limit: int) -> Iterator[str]:
        buffer = bytearray()
        remaining = byte_limit
        try:
            with path.open("rb") as handle:
                while remaining > 0:
                    chunk = handle.read(min(ARCHIVE_CHUNK_SIZE_BYTES, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    buffer.extend(chunk)
                    while (newline_idx := buffer.find(b"\n")) != -1:
                        line = bytes(buffer[:newline_idx]).decode("utf-8")
                        del buffer[: newline_idx + 1]
                        if line:
                            yield line
            if buffer:
                tail = bytes(buffer).decode("utf-8").strip()
                if tail:
                    yield tail
        finally:
            self._release_reader(path)
