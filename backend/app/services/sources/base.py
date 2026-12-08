from __future__ import annotations

import asyncio
import inspect
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ...core.constants import HARDWARE_THRESHOLD_KEYS, UPTIME_PRECISION
from ...core.numeric import finite_float
from ...schemas.common_schemas import ProgressOut
from ...schemas.health_schemas import DeviceInfoOut
from ...schemas.session_schemas import SourceModeEnum
from ...schemas.threshold_schemas import ThresholdsOut


def accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    """Return True if `fn` accepts `kwarg` explicitly or via `**kwargs`."""
    params = inspect.signature(fn).parameters
    return kwarg in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def extract_hardware_thresholds(
    raw: Mapping[str, Any] | ThresholdsOut | None,
) -> dict[str, float]:
    """Extract only finite, non-null hardware threshold overrides."""
    if raw is None:
        return {}
    mapping: Mapping[str, Any] = (
        raw.model_dump() if isinstance(raw, ThresholdsOut) else raw
    )
    cleaned: dict[str, float] = {}
    for key in HARDWARE_THRESHOLD_KEYS:
        numeric = finite_float(mapping.get(key))
        if numeric is not None:
            cleaned[key] = numeric
    return cleaned


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    device: DeviceInfoOut
    hardware_thresholds: dict[str, float]
    step_s: int
    total_rows: int | None
    available_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SourceSample:
    row: dict[str, Any]
    row_index: int
    total_rows: int | None
    looped: bool = False


class PlaybackGate:
    """Thread-safe stop and async pause/resume/interruptible-sleep coordinator."""

    _paused: bool
    _stopped: bool
    _stop_event: threading.Event
    _wake: asyncio.Event
    _stop_signal: asyncio.Event
    _clock_generation: int
    _elapsed_s: float
    _running_since: float | None

    def __init__(self) -> None:
        self._paused = False
        self._stopped = False
        self._stop_event = threading.Event()
        self._wake = asyncio.Event()
        self._stop_signal = asyncio.Event()
        self._clock_generation = 0
        self._elapsed_s = 0.0
        self._running_since = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    @property
    def clock_generation(self) -> int:
        return self._clock_generation

    @property
    def elapsed_s(self) -> float:
        running = (
            time.monotonic() - self._running_since
            if self._running_since is not None
            else 0.0
        )
        return round(max(0.0, self._elapsed_s + running), UPTIME_PRECISION)

    def start_clock(self) -> None:
        if not self._paused and not self._stopped and self._running_since is None:
            self._running_since = time.monotonic()

    def stop_clock(self) -> None:
        if self._running_since is not None:
            self._elapsed_s += max(0.0, time.monotonic() - self._running_since)
            self._running_since = None

    def pause(self) -> None:
        if self._paused or self._stopped:
            return
        self.stop_clock()
        self._paused = True
        self._clock_generation += 1
        self._wake.set()

    def resume(self) -> None:
        if not self._paused or self._stopped:
            return
        self._paused = False
        self.start_clock()
        self._clock_generation += 1
        self._wake.set()

    def request_stop(self) -> None:
        if self._stopped:
            return
        self.stop_clock()
        self._stopped = True
        self._stop_event.set()
        self._clock_generation += 1
        self._stop_signal.set()
        self._wake.set()

    def bump_clock(self) -> None:
        self._clock_generation += 1
        self._wake.set()

    async def wait_stop(self) -> None:
        await self._stop_signal.wait()

    async def wait_until_ready(self) -> bool:
        while self._paused and not self._stopped:
            self._wake.clear()
            if self._paused and not self._stopped:
                await self._wake.wait()
        return not self._stopped

    def _is_interrupted(self, expected_generation: int) -> bool:
        return (
            self._stopped
            or self._paused
            or self._clock_generation != expected_generation
        )

    async def sleep_until(self, deadline: float, expected_generation: int) -> bool:
        """Sleep until monotonic deadline, waking immediately on control events."""
        while not self._stopped:
            if self._paused:
                return await self.wait_until_ready()
            if self._clock_generation != expected_generation:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                await asyncio.sleep(0)
                return not self._stopped
            self._wake.clear()
            if self._is_interrupted(expected_generation):
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=remaining)
            except TimeoutError:
                return not self._stopped
        return False


class TelemetrySource(ABC):
    """Abstract lifecycle contract for decoupled telemetry sample producers."""

    mode: SourceModeEnum

    @abstractmethod
    async def open(self) -> SourceMetadata:
        """Initialize underlying resources and return immutable source metadata."""

    @abstractmethod
    def iter_samples(self) -> AsyncIterator[SourceSample]:
        """Yield telemetry samples while respecting pause, resume, speed, and stop."""

    @abstractmethod
    def set_speed(self, speed: float) -> None: ...

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @abstractmethod
    def request_stop(self) -> None: ...

    @abstractmethod
    def progress(self) -> ProgressOut | None: ...

    @abstractmethod
    async def close(self) -> None: ...
