from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

from linux_sensors import Probe
from realtime_features import DeviceBaseline

from ..core.constants import (
    DEFAULT_REPLAY_SPEED,
    RECORDING_PARSE_ERRORS,
    SESSION_ID_PREFIX,
)
from ..core.ids import new_id
from ..core.time_utils import is_consecutive_minute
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
from ..schemas.telemetry_schemas import CalibrationOut, ForecastOut
from ..schemas.threshold_schemas import ThresholdsOut, ThresholdsUpdateRequest
from .feature_pipeline_service import (
    FeaturePipelineService,
    MinuteContext,
    MinuteRecord,
    aggregate_calibration_minutes,
    validate_calibration_file,
)
from .predictor_service import with_forecast_bounds
from .residual_calibrator import ResidualCalibrator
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
    target_device_id: str


@dataclass(frozen=True, slots=True)
class _CalibrationPrep:
    record: RecordingRecord
    fitted_baseline: DeviceBaseline


@dataclass(frozen=True, slots=True)
class _SessionCommitSpec:
    source: TelemetrySource
    metadata: SourceMetadata
    plan: _StartPlan
    hardware_thresholds: ThresholdsOut
    calibration_prep: _CalibrationPrep | None
    precalibrated: ResidualCalibrator | None


def _effective_calibration_baseline(
    device_id: str,
    fitted: DeviceBaseline,
    options: StartSessionOptions,
) -> DeviceBaseline:
    has_override = (
        options.t_base_cpu_c is not None or options.t_base_gpu_c is not None
    )
    return DeviceBaseline(
        cpu_temp_base_c=(
            options.t_base_cpu_c
            if options.t_base_cpu_c is not None
            else fitted.cpu_temp_base_c
        ),
        gpu_temp_base_c=(
            options.t_base_gpu_c
            if options.t_base_gpu_c is not None
            else fitted.gpu_temp_base_c
        ),
        device_id=device_id,
        method="manual" if has_override else fitted.method,
    )


class SessionManager:
    """Finite-state session orchestrator coordinating sources, inference, and alerts."""

    _deps: SessionDependencies
    _runtime: SessionRuntime
    _runner: SessionRunner
    _lock: asyncio.Lock
    _task: asyncio.Task[None] | None
    _starting: bool

    def __init__(self, deps: SessionDependencies) -> None:
        self._deps = deps
        self._runtime = SessionRuntime(deps.system_service)
        self._runner = SessionRunner(deps, self._runtime)
        self._lock = asyncio.Lock()
        self._task = None
        self._starting = False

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
        async with self._reserve_start():
            self._ensure_live_sensors_available()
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
                target_device_id=request.device_id,
            )
            return await self._start_reserved(plan)

    async def start_replay(self, request: StartReplayRequest) -> SessionStateOut:
        """Validate a cataloged recording and start paced CSV replay."""
        async with self._reserve_start():
            record = await self._validate_recording(request.file_id)
            source_cls = ImportedLogSource if record.is_uploaded else CsvReplaySource
            plan = _StartPlan(
                source_builder=lambda: source_cls(
                    record, speed=request.speed, loop=request.loop
                ),
                recording=record,
                options=request,
                speed=request.speed,
                target_device_id=record.device.device_id,
            )
            return await self._start_reserved(plan)

    async def start_uploaded(
        self,
        record: RecordingRecord,
        options: StartSessionOptions | None = None,
        *,
        speed: float = DEFAULT_REPLAY_SPEED,
        loop: bool = False,
    ) -> SessionStateOut:
        async with self._reserve_start():
            plan = _StartPlan(
                source_builder=lambda: ImportedLogSource(
                    record, speed=speed, loop=loop
                ),
                recording=record,
                options=options or StartSessionOptions(),
                speed=speed,
                target_device_id=record.device.device_id,
            )
            return await self._start_reserved(plan)

    async def pause(self) -> SessionStateOut:
        async with self._lock:
            self._ensure_not_starting()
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
            self._ensure_not_starting()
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
            self._ensure_not_starting()
            await self._stop_worker_and_source()
            async with self._runtime.state_lock:
                self._runtime.state = SessionStateEnum.IDLE
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return snap

    async def reset(self) -> SessionStateOut:
        """Stop active session, clear repositories/pipelines, and return idle state."""
        async with self._lock:
            self._ensure_not_starting()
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
            self._ensure_not_starting()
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
                latest_fc = self._deps.telemetry_repo.latest_forecast
                if latest_fc is not None:
                    dev = self._deps.alert_service.effective_deviation_cpu_c(
                        updated,
                        forecast=latest_fc,
                    )
                    self._deps.telemetry_repo.set_forecast(
                        with_forecast_bounds(latest_fc, dev)
                    )
                snap = self._runtime.snapshot_unlocked(self._deps)
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)
            return updated

    async def shutdown(self) -> None:
        async with self._lock:
            await self._stop_worker_and_source()

    @asynccontextmanager
    async def _reserve_start(self) -> AsyncIterator[None]:
        async with self._lock:
            self._ensure_can_start()
            self._starting = True
        try:
            yield
        finally:
            async with self._lock:
                self._starting = False

    async def _start_reserved(self, plan: _StartPlan) -> SessionStateOut:
        calibration_prep = await self._prepare_calibration_inputs(plan)
        source = plan.source_builder()
        metadata = await source.open()
        try:
            device_id = metadata.device.device_id
            hardware_thresholds = ThresholdsOut().apply_hardware_overrides(
                metadata.hardware_thresholds
            )
            await self._prepare_predictor(device_id, plan.options.model)
            precalibrated = await self._run_precalibration(
                calibration_prep,
                device_id=device_id,
                hardware_thresholds=hardware_thresholds,
                options=plan.options,
            )
            commit_spec = _SessionCommitSpec(
                source=source,
                metadata=metadata,
                plan=plan,
                hardware_thresholds=hardware_thresholds,
                calibration_prep=calibration_prep,
                precalibrated=precalibrated,
            )
            return await self._commit_started_session(commit_spec)
        except BaseException:
            await source.close()
            raise

    async def _prepare_calibration_inputs(
        self,
        plan: _StartPlan,
    ) -> _CalibrationPrep | None:
        cal_id = plan.options.calibration_file_id
        if not cal_id:
            return None
        calib = await self._validate_recording(cal_id)
        await asyncio.to_thread(
            validate_calibration_file,
            calib,
            target_device_id=plan.target_device_id,
            replay_recording=plan.recording,
        )
        fitted = await asyncio.to_thread(
            self._deps.feature_pipeline.compute_baseline_from_csv,
            calib.path,
            plan.target_device_id,
        )
        return _CalibrationPrep(record=calib, fitted_baseline=fitted)

    async def _run_precalibration(
        self,
        calibration_prep: _CalibrationPrep | None,
        *,
        device_id: str,
        hardware_thresholds: ThresholdsOut,
        options: StartSessionOptions,
    ) -> ResidualCalibrator | None:
        if calibration_prep is None:
            return None
        want_remote = options.model != ModelIdEnum.PERSISTENCE.value
        if want_remote and not self._deps.predictor.is_knp_connected():
            return None

        effective_base = _effective_calibration_baseline(
            device_id, calibration_prep.fitted_baseline, options
        )
        records = await asyncio.to_thread(
            aggregate_calibration_minutes,
            calibration_prep.record.path,
            step_s=calibration_prep.record.step_s,
            baseline=effective_base,
        )
        cal_thresholds = hardware_thresholds.model_copy(
            update={
                "t_base_cpu_c": effective_base.cpu_temp_base_c,
                "t_base_gpu_c": effective_base.gpu_temp_base_c,
            }
        )
        calibrator = await self._calibrate_over_records(
            records,
            cal_thresholds,
            options.model,
        )
        calibrator.reset_continuity()
        await self._deps.predictor.reset_device(
            device_id,
            notify_remote=want_remote and self._deps.predictor.is_knp_connected(),
        )
        self._deps.predictor.reset_fallback_state()
        return calibrator

    async def _calibrate_over_records(
        self,
        records: list[MinuteRecord],
        thresholds: ThresholdsOut,
        requested_model: ModelSelection,
    ) -> ResidualCalibrator:
        calibrator = ResidualCalibrator()
        previous: ForecastOut | None = None
        previous_ts: str | None = None
        for minute_record in records:
            matched_prev = self._match_calibration_prev(
                previous, previous_ts, minute_record
            )
            outcome = await self._deps.predictor.predict(
                minute_record,
                requested_model=requested_model,
            )
            minute_out = FeaturePipelineService.record_to_minute_out(
                minute_record,
                MinuteContext(
                    active_model=outcome.forecast.model_name,
                    predicted_cpu_temp_c=(
                        matched_prev.pred_cpu_temp_c if matched_prev else None
                    ),
                    predicted_gpu_temp_c=(
                        matched_prev.pred_gpu_temp_c if matched_prev else None
                    ),
                ),
            )
            calibrator.observe(
                minute_out,
                thresholds,
                previous_forecast=matched_prev,
                active_forecast=outcome.forecast,
            )
            previous = outcome.forecast
            previous_ts = minute_record.timestamp
        return calibrator

    @staticmethod
    def _match_calibration_prev(
        previous: ForecastOut | None,
        previous_ts: str | None,
        minute_record: MinuteRecord,
    ) -> ForecastOut | None:
        if previous is None or minute_record.history_reset:
            return None
        if previous.target_timestamp != minute_record.timestamp:
            return None
        if not is_consecutive_minute(previous_ts, minute_record.timestamp):
            return None
        return previous

    async def _commit_started_session(
        self,
        spec: _SessionCommitSpec,
    ) -> SessionStateOut:
        async with self._lock:
            await self._stop_worker_and_source()
            device_id = spec.metadata.device.device_id
            async with self._runtime.state_lock:
                self._runtime.clear_runtime_stores_unlocked(self._deps)
                if spec.calibration_prep is not None:
                    self._deps.feature_pipeline.register_baseline(
                        spec.calibration_prep.fitted_baseline
                    )
                self._deps.feature_pipeline.configure_for_step(spec.metadata.step_s)
                thresholds = self._deps.feature_pipeline.apply_initial_baselines(
                    device_id,
                    spec.hardware_thresholds,
                    spec.plan.options,
                )
                if spec.precalibrated is not None:
                    self._deps.alert_service.adopt_calibrator(spec.precalibrated)
                self._runtime.activate_unlocked(
                    session_id=new_id(SESSION_ID_PREFIX),
                    source=spec.source,
                    metadata=spec.metadata,
                    recording=spec.plan.recording,
                )
                self._runtime.hardware_thresholds = spec.hardware_thresholds
                self._runtime.thresholds = thresholds
                self._runtime.speed = spec.plan.speed
                self._runtime.requested_model = spec.plan.options.model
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
                self._runner.run_session(run_id, spec.source),
                name=_WORKER_TASK_NAME,
            )
            return snap

    def _ensure_can_start(self) -> None:
        if self._starting or self._runtime.state in _ACTIVE_STATES:
            raise ConflictError(
                "Сессия уже активна. Сначала остановите или сбросьте текущую сессию."
            )

    def _ensure_not_starting(self) -> None:
        if self._starting:
            raise ConflictError("Операция недоступна во время запуска сессии.")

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
