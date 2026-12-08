from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from linux_sensors import Probe

from ..core.config import Config
from ..core.constants import DEFAULT_REPLAY_SPEED
from ..repositories.event_repository import EventRepository
from ..repositories.recording_inspector import RecordingRecord
from ..repositories.recording_repository import RecordingRepository
from ..repositories.telemetry_repository import TelemetryRepository
from ..schemas.common_schemas import ModelSelection, ProgressOut
from ..schemas.event_schemas import HealthAssessmentOut
from ..schemas.health_schemas import DeviceInfoOut
from ..schemas.session_schemas import (
    SessionStateEnum,
    SessionStateOut,
    SourceModeEnum,
)
from ..schemas.telemetry_schemas import ForecastOut
from ..schemas.threshold_schemas import ThresholdsOut
from .alert_service import AlertService
from .feature_pipeline_service import FeaturePipelineService
from .predictor_service import PredictorRouter
from .sources.base import SourceMetadata, TelemetrySource
from .stream_broadcaster import StreamBroadcaster
from .system_service import SystemService


@dataclass(frozen=True, slots=True)
class SessionDependencies:
    config: Config
    recordings: RecordingRepository
    telemetry_repo: TelemetryRepository
    event_repo: EventRepository
    feature_pipeline: FeaturePipelineService
    predictor: PredictorRouter
    alert_service: AlertService
    broadcaster: StreamBroadcaster
    system_service: SystemService
    probe_factory: Callable[..., Any] = Probe


class SessionRuntime:
    """Mutable runtime state shared between SessionManager and SessionRunner."""

    state_lock: asyncio.Lock
    session_id: str | None
    state: SessionStateEnum
    mode: SourceModeEnum | None
    recording: RecordingRecord | None
    device: DeviceInfoOut
    fields_available: tuple[str, ...]
    hardware_thresholds: ThresholdsOut
    thresholds: ThresholdsOut
    speed: float
    requested_model: ModelSelection
    health: HealthAssessmentOut
    error_message: str | None
    source: TelemetrySource | None
    stop_requested: bool
    last_progress: ProgressOut | None
    pending_forecast: ForecastOut | None
    pending_forecast_ts: str | None
    pending_forecast_device_id: str | None

    def __init__(self, system_service: SystemService) -> None:
        self.state_lock = asyncio.Lock()
        self.session_id = None
        self.state = SessionStateEnum.IDLE
        self.mode = None
        self.recording = None
        self.speed = DEFAULT_REPLAY_SPEED
        self.requested_model = "auto"
        self.health = AlertService.unknown_health()
        self.error_message = None
        self.source = None
        self.stop_requested = False
        self.last_progress = None
        self.pending_forecast = None
        self.pending_forecast_ts = None
        self.pending_forecast_device_id = None
        self.apply_host_defaults(system_service)

    def apply_host_defaults(self, system_service: SystemService) -> None:
        caps = system_service.capabilities
        self.device = caps.device.model_copy()
        self.fields_available = tuple(caps.fields_available)
        self.hardware_thresholds = ThresholdsOut().apply_hardware_overrides(
            caps.hardware_thresholds
        )
        self.thresholds = self.hardware_thresholds.model_copy()

    def clear_runtime_stores_unlocked(self, deps: SessionDependencies) -> None:
        deps.telemetry_repo.clear()
        deps.event_repo.clear()
        deps.alert_service.reset()
        deps.feature_pipeline.reset_all(keep_baselines=False)
        self.health = AlertService.unknown_health()
        self.pending_forecast = None
        self.pending_forecast_ts = None
        self.pending_forecast_device_id = None

    def activate_unlocked(
        self,
        *,
        session_id: str,
        source: TelemetrySource,
        metadata: SourceMetadata,
        recording: RecordingRecord | None,
    ) -> None:
        self.session_id = session_id
        self.state = SessionStateEnum.RUNNING
        self.mode = source.mode
        self.recording = recording
        self.device = metadata.device.model_copy()
        self.fields_available = tuple(metadata.available_fields)
        self.error_message = None
        self.source = source
        self.stop_requested = False
        self.last_progress = source.progress()

    def reset_to_idle_unlocked(self, deps: SessionDependencies) -> None:
        self.clear_runtime_stores_unlocked(deps)
        self.session_id = None
        self.state = SessionStateEnum.IDLE
        self.mode = None
        self.recording = None
        self.speed = DEFAULT_REPLAY_SPEED
        self.requested_model = "auto"
        self.error_message = None
        self.last_progress = None
        self.apply_host_defaults(deps.system_service)

    def is_active_run(self, run_id: str) -> bool:
        return self.session_id == run_id and not self.stop_requested

    def snapshot_unlocked(self, deps: SessionDependencies) -> SessionStateOut:
        progress = (
            self.source.progress() if self.source is not None else self.last_progress
        )
        return SessionStateOut(
            session_id=self.session_id,
            state=self.state,
            mode=self.mode,
            file_id=self.recording.file_id if self.recording else None,
            filename=self.recording.filename if self.recording else None,
            device=self.device.model_copy(),
            speed=self.speed,
            progress=progress,
            active_model=deps.predictor.active_model_id(self.requested_model),
            model_version=deps.predictor.active_model_version(self.requested_model),
            knp_connected=deps.predictor.is_knp_connected(),
            calibration=deps.alert_service.calibration_status(self.thresholds),
            health=self.health.model_copy(),
            thresholds=self.thresholds.model_copy(),
            latest_tick=deps.telemetry_repo.latest_tick,
            latest_minute=deps.telemetry_repo.latest_minute,
            forecast=deps.telemetry_repo.latest_forecast,
            error_message=self.error_message,
        )
