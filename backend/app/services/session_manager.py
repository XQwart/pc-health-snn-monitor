from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from linux_sensors import Probe

from ..core.constants import (
    DEFAULT_REPLAY_SPEED,
    RECORDING_PARSE_ERRORS,
    SESSION_ID_PREFIX,
)
from ..core.ids import new_id
from ..exceptions.base_exceptions import (
    ConflictError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)
from ..repositories.recording_inspector import RecordingRecord
from ..schemas.common_schemas import ModelIdEnum, ModelSelection
from ..schemas.health_schemas import DeviceInfoOut
from ..schemas.session_schemas import (
    SessionStateEnum,
    SessionStateOut,
    SourceModeEnum,
    StartLiveRequest,
    StartReplayRequest,
    StartSessionOptions,
)
from ..schemas.stream_events import SnapshotPayload, StreamEventType
from ..schemas.telemetry_schemas import CalibrationOut
from ..schemas.threshold_schemas import ThresholdsOut, ThresholdsUpdateRequest
from .session_runner import SessionRunner
from .session_state import SessionDependencies, SessionRuntime
from .sources.base import SourceMetadata, TelemetrySource
from .sources.csv_replay_source import CsvReplaySource
from .sources.imported_log_source import ImportedLogSource
from .sources.live_linux_source import LiveLinuxSource, LiveSourceConfig

_WORKER_TASK_NAME: str = "session-worker"
_ACTIVE_STATES: frozenset[SessionStateEnum] = frozenset(
    {SessionStateEnum.RUNNING, SessionStateEnum.PAUSED}
)
_REPLAY_MODES: frozenset[SourceModeEnum] = frozenset(
    {SourceModeEnum.REPLAY, SourceModeEnum.UPLOADED}
)


@dataclass(frozen=True, slots=True)
class _StartPlan:
    source_builder: Callable[[], TelemetrySource]
    recording: RecordingRecord | None
    options: StartSessionOptions
    speed: float


@dataclass(frozen=True, slots=True)
class _SessionInitSpec:
    source: TelemetrySource
    metadata: SourceMetadata
    recording: RecordingRecord | None
    options: StartSessionOptions
    calibration_record: RecordingRecord | None
    speed: float


class SessionManager:
    """Finite-state session orchestrator coordinating sources, inference, and alerts."""

    _deps: SessionDependencies
    _runtime: SessionRuntime
    _runner: SessionRunner
    _lock: asyncio.Lock
    _task: asyncio.Task[None] | None

    def __init__(self, deps: SessionDependencies) -> None:
        self._deps = deps
        self._runtime = SessionRuntime(deps.system_service)
        self._runner = SessionRunner(deps, self._runtime)
        self._lock = asyncio.Lock()
        self._task = None

    @property
    def session_id(self) -> str | None:
        return self._runtime.session_id

    @property
    def state(self) -> SessionStateEnum:
        return self._runtime.state

    @property
    def mode(self) -> SourceModeEnum | None:
        return self._runtime.mode

    @property
    def device(self) -> DeviceInfoOut:
        return self._runtime.device.model_copy()

    @property
    def thresholds(self) -> ThresholdsOut:
        return self._runtime.thresholds.model_copy()

    @property
    def hardware_thresholds(self) -> ThresholdsOut:
        return self._runtime.hardware_thresholds.model_copy()

    @property
    def fields_available(self) -> tuple[str, ...]:
        return self._runtime.fields_available

    def calibration(self) -> CalibrationOut:
        return self._deps.alert_service.calibration_status(self._runtime.thresholds)

    def snapshot(self) -> SessionStateOut:
        return self._runtime.snapshot_unlocked(self._deps)

    async def start_live(self, request: StartLiveRequest) -> SessionStateOut:
        """Validate sensor availability, open LiveLinuxSource, and start monitoring."""
        source_cfg = LiveSourceConfig(
            device_id=request.device_id,
            gpu_backend=request.gpu_backend,
            timezone=self._deps.config.default_timezone,
        )

        def _build() -> TelemetrySource:
            return LiveLinuxSource(
                source_cfg,
                probe_factory=self._deps.probe_factory,
                probe_lock=self._deps.system_service.probe_lock,
                on_clock_tick=self._runner.on_live_clock_tick,
            )

        plan = _StartPlan(
            source_builder=_build,
            recording=None,
            options=request,
            speed=DEFAULT_REPLAY_SPEED,
        )
        return await self._start_with_source(plan, require_live_sensors=True)

    async def start_replay(self, request: StartReplayRequest) -> SessionStateOut:
        """Validate a cataloged recording and start paced CSV replay."""
        async with self._lock:
            self._ensure_can_start()
            record = await self._validate_recording(request.file_id)
            source_cls = ImportedLogSource if record.is_uploaded else CsvReplaySource
            plan = _StartPlan(
                source_builder=lambda: source_cls(
                    record, speed=request.speed, loop=request.loop
                ),
                recording=record,
                options=request,
                speed=request.speed,
            )
            return await self._start_with_source_locked(plan)

    async def start_uploaded(
        self,
        record: RecordingRecord,
        options: StartSessionOptions | None = None,
        *,
        speed: float = DEFAULT_REPLAY_SPEED,
        loop: bool = False,
    ) -> SessionStateOut:
        plan = _StartPlan(
            source_builder=lambda: ImportedLogSource(record, speed=speed, loop=loop),
            recording=record,
            options=options or StartSessionOptions(),
            speed=speed,
        )
        return await self._start_with_source(plan)

    async def pause(self) -> SessionStateOut:
        async with self._lock:
            if (
                self._runtime.state is not SessionStateEnum.RUNNING
                or self._runtime.source is None
            ):
                raise ConflictError("Пауза доступна только для запущенной сессии.")
            async with self._runtime.state_lock:
                self._runtime.source.pause()
                self._runtime.state = SessionStateEnum.PAUSED
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return snap

    async def resume(self) -> SessionStateOut:
        async with self._lock:
            if (
                self._runtime.state is not SessionStateEnum.PAUSED
                or self._runtime.source is None
            ):
                raise ConflictError(
                    "Возобновление доступно только для приостановленной сессии."
                )
            async with self._runtime.state_lock:
                self._runtime.source.resume()
                self._runtime.state = SessionStateEnum.RUNNING
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return snap

    async def stop(self) -> SessionStateOut:
        """Stop active source while preserving collected history and events."""
        async with self._lock:
            await self._stop_worker_and_source()
            async with self._runtime.state_lock:
                self._runtime.state = SessionStateEnum.IDLE
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return snap

    async def reset(self) -> SessionStateOut:
        """Stop active session, clear repositories/pipelines, and return idle state."""
        async with self._lock:
            await self._stop_worker_and_source()
            device_id = self._runtime.device.device_id
            notify_remote = (
                self._runtime.session_id is not None
                and self._runtime.requested_model != ModelIdEnum.PERSISTENCE.value
                and self._deps.predictor.is_knp_connected()
            )
            await self._deps.predictor.reset_device(
                device_id, notify_remote=notify_remote
            )
            self._deps.predictor.reset_fallback_state()

            async with self._runtime.state_lock:
                self._runtime.reset_to_idle_unlocked(self._deps)
                snap = self._runtime.snapshot_unlocked(self._deps)

            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            self._deps.broadcaster.broadcast(
                StreamEventType.SNAPSHOT,
                SnapshotPayload(session=snap, history=[], events=[]),
            )
            return snap

    async def set_speed(self, speed: float) -> SessionStateOut:
        async with self._lock:
            if (
                self._runtime.state not in _ACTIVE_STATES
                or self._runtime.mode not in _REPLAY_MODES
                or self._runtime.source is None
            ):
                raise ConflictError(
                    "Изменение скорости доступно только при воспроизведении записи."
                )
            async with self._runtime.state_lock:
                self._runtime.source.set_speed(speed)
                self._runtime.speed = speed
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return snap

    async def update_thresholds(
        self,
        patch: ThresholdsUpdateRequest,
    ) -> ThresholdsOut:
        """Apply partial threshold updates atomically and sync baseline/calibrator."""
        async with self._lock:
            async with self._runtime.state_lock:
                device_id = self._runtime.device.device_id
                updated = self._runtime.thresholds.apply_patch(patch)
                self._deps.feature_pipeline.sync_manual_baseline(
                    device_id, patch, updated
                )
                self._runtime.thresholds = updated
                self._deps.alert_service.on_thresholds_updated(
                    updated,
                    fallback_t_base_cpu_c=self._deps.feature_pipeline.get_baseline(
                        device_id
                    ),
                    fallback_t_base_gpu_c=self._deps.feature_pipeline.get_gpu_baseline(
                        device_id
                    ),
                )
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return updated

    async def shutdown(self) -> None:
        async with self._lock:
            await self._stop_worker_and_source()

    async def _start_with_source(
        self,
        plan: _StartPlan,
        *,
        require_live_sensors: bool = False,
    ) -> SessionStateOut:
        async with self._lock:
            self._ensure_can_start()
            if require_live_sensors:
                self._ensure_live_sensors_available()
            return await self._start_with_source_locked(plan)

    async def _start_with_source_locked(self, plan: _StartPlan) -> SessionStateOut:
        calibration_record = await self._resolve_calibration_record(
            plan.options.calibration_file_id
        )
        await self._stop_worker_and_source()
        source = plan.source_builder()
        metadata = await source.open()
        try:
            await self._prepare_predictor(
                metadata.device.device_id, plan.options.model
            )
            init_spec = _SessionInitSpec(
                source=source,
                metadata=metadata,
                recording=plan.recording,
                options=plan.options,
                calibration_record=calibration_record,
                speed=plan.speed,
            )
            thresholds = await self._prepare_session_state(init_spec)
            device_id = metadata.device.device_id
            self._deps.alert_service.on_thresholds_updated(
                thresholds,
                fallback_t_base_cpu_c=self._deps.feature_pipeline.get_baseline(
                    device_id
                ),
                fallback_t_base_gpu_c=self._deps.feature_pipeline.get_gpu_baseline(
                    device_id
                ),
            )
            snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            self._deps.broadcaster.broadcast(
                StreamEventType.SNAPSHOT,
                SnapshotPayload(session=snap, history=[], events=[]),
            )
            run_id = self._runtime.session_id or ""
            self._task = asyncio.create_task(
                self._runner.run_session(run_id, source),
                name=_WORKER_TASK_NAME,
            )
            return snap
        except BaseException:
            await source.close()
            raise

    def _ensure_can_start(self) -> None:
        if self._runtime.state in _ACTIVE_STATES:
            raise ConflictError(
                "Сессия уже активна. Сначала остановите или сбросьте текущую сессию."
            )

    def _ensure_live_sensors_available(self) -> None:
        caps = self._deps.system_service.capabilities
        if (
            self._deps.probe_factory is Probe
            and caps.probe_available
            and not caps.has_cpu_sensor
        ):
            raise ServiceUnavailableError("Датчик температуры CPU недоступен.")

    async def _validate_recording(self, file_id: str) -> RecordingRecord:
        try:
            return await asyncio.to_thread(
                self._deps.recordings.validate_file, file_id
            )
        except RECORDING_PARSE_ERRORS as exc:
            raise UnprocessableEntityError(
                f"Не удалось прочитать файл записи '{file_id}': {exc}"
            ) from exc

    async def _resolve_calibration_record(
        self,
        calibration_file_id: str | None,
    ) -> RecordingRecord | None:
        if not calibration_file_id:
            return None
        return await asyncio.to_thread(self._deps.recordings.get, calibration_file_id)

    async def _prepare_predictor(
        self,
        device_id: str,
        requested_model: ModelSelection,
    ) -> None:
        want_remote = requested_model != ModelIdEnum.PERSISTENCE.value
        self._deps.predictor.reset_fallback_state()
        if want_remote and not self._deps.predictor.is_knp_connected():
            await self._deps.predictor.check_health()
        await self._deps.predictor.reset_device(
            device_id,
            notify_remote=want_remote and self._deps.predictor.is_knp_connected(),
        )

    async def _prepare_session_state(self, spec: _SessionInitSpec) -> ThresholdsOut:
        hardware_thresholds = ThresholdsOut().apply_hardware_overrides(
            spec.metadata.hardware_thresholds
        )
        device_id = spec.metadata.device.device_id

        async with self._runtime.state_lock:
            self._runtime.clear_runtime_stores_unlocked(self._deps)

        if spec.calibration_record is not None:
            await self._fit_calibration_baseline(spec.calibration_record, device_id)

        async with self._runtime.state_lock:
            self._deps.feature_pipeline.configure_for_step(spec.metadata.step_s)
            thresholds = self._deps.feature_pipeline.apply_initial_baselines(
                device_id,
                hardware_thresholds,
                spec.options,
            )
            self._runtime.activate_unlocked(
                session_id=new_id(SESSION_ID_PREFIX),
                source=spec.source,
                metadata=spec.metadata,
                recording=spec.recording,
            )
            self._runtime.hardware_thresholds = hardware_thresholds
            self._runtime.thresholds = thresholds
            self._runtime.speed = spec.speed
            self._runtime.requested_model = spec.options.model
            return thresholds

    async def _fit_calibration_baseline(
        self,
        calibration_record: RecordingRecord,
        target_device_id: str,
    ) -> None:
        source_device_id = calibration_record.device.device_id
        baseline = await asyncio.to_thread(
            self._deps.feature_pipeline.fit_baseline_from_csv,
            calibration_record.path,
            source_device_id,
        )
        if source_device_id != target_device_id:
            self._deps.feature_pipeline.set_baseline(
                target_device_id,
                baseline.cpu_temp_base_c,
                baseline.gpu_temp_base_c,
            )

    async def _stop_worker_and_source(self) -> None:
        self._runtime.stop_requested = True
        source = self._runtime.source
        task = self._task
        self._runtime.source = None
        self._task = None
        if source is not None:
            self._runtime.last_progress = source.progress()
            source.request_stop()
        if task is not None:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if source is not None:
            await source.close()


__all__ = ["SessionDependencies", "SessionManager"]
