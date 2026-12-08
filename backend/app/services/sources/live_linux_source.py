from __future__ import annotations

import asyncio
import inspect
import logging
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from functools import partial
from typing import Any

from linux_sensors import VALUE_FIELDS, Probe, clean

from ...core.constants import (
    DEFAULT_DEVICE_ID,
    DEFAULT_TIMEZONE,
    LIVE_CLOCK_FLUSH_INTERVAL_S,
    LIVE_POLL_INTERVAL_S,
)
from ...core.time_utils import utc_now_iso
from ...exceptions.base_exceptions import ConflictError, ServiceUnavailableError
from ...schemas.common_schemas import GpuBackendRequest, ProgressOut
from ...schemas.health_schemas import DeviceInfoOut
from ...schemas.session_schemas import SourceModeEnum
from .base import (
    PlaybackGate,
    SourceMetadata,
    SourceSample,
    TelemetrySource,
    accepts_kwarg,
    extract_hardware_thresholds,
)

logger = logging.getLogger(__name__)

_DEFAULT_SETTLE_GPU_MAX_S: float = 8.0
_MIN_POLL_INTERVAL_S: float = 0.05
_MIN_CLOCK_FLUSH_INTERVAL_S: float = 0.1
_MIN_SETTLE_GPU_MAX_S: float = 0.1
_LIVE_STEP_SECONDS: int = 1
_LIVE_EXECUTOR_PREFIX: str = "live-sensor"
_SETTLE_STOP_TASK_NAME: str = "live-settle-stop"
_POLL_STOP_TASK_NAME: str = "live-poll-stop"


@dataclass(frozen=True, slots=True)
class LiveSourceConfig:
    device_id: str = DEFAULT_DEVICE_ID
    gpu_backend: GpuBackendRequest = "auto"
    timezone: str = DEFAULT_TIMEZONE
    poll_interval_s: float = LIVE_POLL_INTERVAL_S
    clock_flush_interval_s: float = LIVE_CLOCK_FLUSH_INTERVAL_S
    settle_gpu_max_s: float = _DEFAULT_SETTLE_GPU_MAX_S


def _silence_future_exception(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()


class LiveLinuxSource(TelemetrySource):
    """Live Linux sensor source executing Probe calls on a single-thread executor."""

    mode: SourceModeEnum = SourceModeEnum.LIVE

    _config: LiveSourceConfig
    _probe_factory: Callable[..., Any]
    _probe_lock: asyncio.Lock | None
    _poll_interval_s: float
    _clock_flush_interval_s: float
    _settle_gpu_max_s: float
    _on_clock_tick: Callable[[str], Awaitable[None] | None] | None
    _gate: PlaybackGate
    _pool: ThreadPoolExecutor | None
    _probe: Any | None
    _lock_acquired: bool
    _metadata: SourceMetadata | None
    _available_fields: frozenset[str]
    _hardware_thresholds: dict[str, float]
    _sample_count: int
    _last_timestamp: str | None

    def __init__(
        self,
        config: LiveSourceConfig | None = None,
        *,
        probe_factory: Callable[..., Any] = Probe,
        probe_lock: asyncio.Lock | None = None,
        on_clock_tick: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> None:
        resolved = config or LiveSourceConfig()
        self._config = resolved
        self._probe_factory = probe_factory
        self._probe_lock = probe_lock
        self._poll_interval_s = max(_MIN_POLL_INTERVAL_S, resolved.poll_interval_s)
        self._clock_flush_interval_s = max(
            _MIN_CLOCK_FLUSH_INTERVAL_S, resolved.clock_flush_interval_s
        )
        self._settle_gpu_max_s = max(_MIN_SETTLE_GPU_MAX_S, resolved.settle_gpu_max_s)
        self._on_clock_tick = on_clock_tick
        self._gate = PlaybackGate()
        self._pool = None
        self._probe = None
        self._lock_acquired = False
        self._metadata = None
        self._available_fields = frozenset()
        self._hardware_thresholds = {}
        self._sample_count = 0
        self._last_timestamp = None

    @property
    def metadata(self) -> SourceMetadata | None:
        return self._metadata

    async def open(self) -> SourceMetadata:
        if self._metadata is not None:
            return self._metadata
        if self._probe_factory is Probe and not sys.platform.startswith("linux"):
            raise ServiceUnavailableError("Живые датчики доступны только на Linux.")

        if self._probe_lock is not None:
            await self._probe_lock.acquire()
            self._lock_acquired = True

        # psutil CPU baselines and NVML handles are pinned to one worker thread.
        self._pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=_LIVE_EXECUTOR_PREFIX,
        )
        try:
            probe = await self._run_in_pool(
                partial(self._probe_factory, gpu_backend=self._config.gpu_backend)
            )
            self._probe = probe
            available = tuple(getattr(probe, "available", ()))
            if "cpu_temp_c" not in available:
                raise ServiceUnavailableError("Датчик температуры CPU недоступен.")

            device = await self._run_in_pool(self._build_device_info, probe)
            thresholds = extract_hardware_thresholds(getattr(probe, "thresholds", None))
            self._available_fields = frozenset(available)
            self._hardware_thresholds = thresholds
            self._metadata = SourceMetadata(
                device=device,
                hardware_thresholds=dict(thresholds),
                step_s=_LIVE_STEP_SECONDS,
                total_rows=None,
                available_fields=available,
            )
            return self._metadata
        except BaseException:
            await self.close()
            raise

    def set_speed(self, speed: float) -> None:
        raise ConflictError(
            "Изменение скорости недоступно в режиме живого мониторинга."
        )

    def pause(self) -> None:
        self._gate.pause()

    def resume(self) -> None:
        self._gate.resume()

    def request_stop(self) -> None:
        self._gate.request_stop()

    def progress(self) -> ProgressOut | None:
        return ProgressOut(
            current_row=self._sample_count,
            total_rows=None,
            percent=None,
            elapsed_s=self._gate.elapsed_s,
        )

    async def iter_samples(self) -> AsyncIterator[SourceSample]:
        if self._metadata is None:
            await self.open()
        self._gate.start_clock()
        try:
            if not await self._prepare_sampling():
                return
            while await self._gate.wait_until_ready():
                cycle_start = time.monotonic()
                generation = self._gate.clock_generation
                values = await self._poll_once()
                if values is None:
                    break
                sample = self._build_sample(values)
                if sample is not None:
                    yield sample
                next_deadline = cycle_start + self._poll_interval_s
                if not await self._gate.sleep_until(next_deadline, generation):
                    break
        finally:
            self._gate.stop_clock()

    async def _prepare_sampling(self) -> bool:
        probe = self._probe
        if probe is None or self._gate.stopped:
            return False
        settle_future = self._run_in_pool(self._call_settle_gpu, probe)
        await self._await_bounded_settle(settle_future)
        if self._gate.stopped:
            return False
        await self._run_in_pool(probe.prime)
        if self._gate.stopped:
            return False
        deadline = time.monotonic() + self._poll_interval_s
        return await self._gate.sleep_until(deadline, self._gate.clock_generation)

    @asynccontextmanager
    async def _stop_watcher(
        self,
        pending_future: asyncio.Future[Any],
        task_name: str,
    ) -> AsyncIterator[asyncio.Task[None]]:
        stop_task = asyncio.create_task(self._gate.wait_stop(), name=task_name)
        try:
            yield stop_task
        except asyncio.CancelledError:
            self._gate.request_stop()
            pending_future.add_done_callback(_silence_future_exception)
            raise
        finally:
            stop_task.cancel()
            with suppress(asyncio.CancelledError):
                await stop_task

    async def _await_bounded_settle(self, settle_future: asyncio.Future[Any]) -> None:
        async with self._stop_watcher(
            settle_future, _SETTLE_STOP_TASK_NAME
        ) as stop_task:
            done, _ = await asyncio.wait(
                {settle_future, stop_task},
                timeout=self._settle_gpu_max_s + self._poll_interval_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if settle_future in done:
                settle_future.result()
                return
            settle_future.add_done_callback(_silence_future_exception)
            if stop_task not in done:
                logger.warning(
                    "GPU settle exceeded %.1fs timeout; continuing live startup",
                    self._settle_gpu_max_s,
                )

    async def _poll_once(self) -> dict[str, Any] | None:
        probe = self._probe
        if probe is None or self._gate.stopped:
            return None
        poll_future = self._run_in_pool(probe.poll)
        async with self._stop_watcher(poll_future, _POLL_STOP_TASK_NAME) as stop_task:
            while not poll_future.done():
                done, _ = await asyncio.wait(
                    {poll_future, stop_task},
                    timeout=self._clock_flush_interval_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done or self._gate.stopped:
                    poll_future.add_done_callback(_silence_future_exception)
                    return None
                if not done and not self._gate.paused:
                    await self._notify_clock_tick()
            return dict(poll_future.result())

    def _build_sample(self, values: dict[str, Any]) -> SourceSample | None:
        if self._gate.paused or self._gate.stopped:
            return None
        timestamp = utc_now_iso()
        if timestamp == self._last_timestamp:
            return None
        self._last_timestamp = timestamp
        power_limit = self._hardware_thresholds.get("gpu_power_limit_w")
        tick: dict[str, Any] = {
            "timestamp": timestamp,
            "device_id": self._config.device_id,
            "stage": "",
            "source": "pc",
        }
        for field in VALUE_FIELDS:
            tick[field] = (
                clean(field, values.get(field), power_limit)
                if field in self._available_fields
                else None
            )
        self._sample_count += 1
        return SourceSample(
            row=tick,
            row_index=self._sample_count,
            total_rows=None,
            looped=False,
        )

    async def _notify_clock_tick(self) -> None:
        if self._on_clock_tick is None:
            return
        result = self._on_clock_tick(utc_now_iso())
        if inspect.isawaitable(result):
            await result

    def _build_device_info(self, probe: Any) -> DeviceInfoOut:
        return DeviceInfoOut.from_probe(
            probe,
            device_id=self._config.device_id,
            timezone=self._config.timezone,
        )

    def _call_settle_gpu(self, probe: Any) -> Any:
        settle = getattr(probe, "settle_gpu", None)
        if not callable(settle):
            return None
        stopped_fn = self._gate.stop_event.is_set
        if accepts_kwarg(settle, "max_s"):
            return settle(time, stopped_fn, max_s=self._settle_gpu_max_s)
        return settle(time, stopped_fn)

    def _run_in_pool(self, fn: Callable[..., Any], *args: Any) -> asyncio.Future[Any]:
        if self._pool is None:
            raise RuntimeError("Live sensor executor is closed.")
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._pool, partial(fn, *args))

    async def close(self) -> None:
        self._gate.request_stop()
        probe = self._probe
        self._probe = None
        pool = self._pool
        self._pool = None
        try:
            if probe is not None and pool is not None:
                with suppress(Exception):
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(pool, probe.close)
            elif probe is not None:
                with suppress(Exception):
                    probe.close()
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            if self._lock_acquired and self._probe_lock is not None:
                self._lock_acquired = False
                self._probe_lock.release()
