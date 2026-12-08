from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import telemetry_importer.adapters  # noqa: F401
from linux_sensors import Probe, cpu_temperature_sources
from telemetry_importer.registry import default_registry

from ..core.config import Config
from ..core.constants import (
    APP_VERSION,
    DEFAULT_DEVICE_ID,
    KNP_HEALTH_PROBE_TIMEOUT_S,
    KNP_PREDICT_PATH,
    PERSISTENCE_MODEL_VERSION,
    UPTIME_PRECISION,
)
from ..repositories.recording_repository import RecordingRepository
from ..schemas.common_schemas import GpuBackendEnum, ModelIdEnum
from ..schemas.health_schemas import (
    DeviceInfoOut,
    HealthCheckResponse,
    ModelsListResponse,
    ModelStatusOut,
    RecordingOut,
    SystemInfoResponse,
)
from ..schemas.session_schemas import SessionStateOut
from ..schemas.threshold_schemas import ThresholdsOut
from .predictor_service import KnpHealthInfo, PredictorRouter
from .sources.base import accepts_kwarg, extract_hardware_thresholds

logger = logging.getLogger(__name__)

_PERSISTENCE_MODEL_NAME: str = "Persistence"
_PERSISTENCE_DESCRIPTION: str = "Последняя минутная температура"
_KNP_MODEL_NAME: str = "KNP SNN"
_KNP_DESCRIPTION: str = "Внешний сервис прогноза"
_BUILTIN_IMPORT_SOURCES: tuple[str, ...] = ("auto", "unified")
_PROBE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    RuntimeError,
    ImportError,
    ValueError,
    TypeError,
)


@dataclass(frozen=True, slots=True)
class HostCapabilities:
    """Cached snapshot of host device metadata and Linux sensor availability."""

    device: DeviceInfoOut
    has_cpu_sensor: bool
    gpu_backend: GpuBackendEnum
    probe_available: bool
    fields_available: tuple[str, ...] = ()
    hardware_thresholds: dict[str, float] = field(default_factory=dict)


def _instantiate_probe(probe_factory: Callable[..., Any]) -> Any:
    if accepts_kwarg(probe_factory, "gpu_backend"):
        return probe_factory(gpu_backend="auto")
    return probe_factory()


def _quick_cpu_sensor_available(probe_factory: Callable[..., Any]) -> bool:
    if probe_factory is not Probe or not sys.platform.startswith("linux"):
        return False
    try:
        return bool(cpu_temperature_sources(Path("/"))[0])
    except OSError:
        return False


class SystemService:
    """Host capability discovery, KNP health probing, and system/model DTO builders."""

    _config: Config
    _recordings: RecordingRepository | None
    _predictor: PredictorRouter | None
    _probe_factory: Callable[..., Any]
    _probe_lock: asyncio.Lock
    _started_at: float
    _capabilities: HostCapabilities

    def __init__(
        self,
        config: Config,
        *,
        recordings: RecordingRepository | None = None,
        predictor: PredictorRouter | None = None,
        probe_factory: Callable[..., Any] = Probe,
    ) -> None:
        self._config = config
        self._recordings = recordings
        self._predictor = predictor
        self._probe_factory = probe_factory
        self._probe_lock = asyncio.Lock()
        self._started_at = time.monotonic()
        self._capabilities = self._default_capabilities()

    @property
    def capabilities(self) -> HostCapabilities:
        return self._capabilities

    @property
    def probe_lock(self) -> asyncio.Lock:
        return self._probe_lock

    @property
    def uptime_s(self) -> float:
        return round(max(0.0, time.monotonic() - self._started_at), UPTIME_PRECISION)

    async def discover_host(self) -> HostCapabilities:
        """Probe host sensors once under probe_lock and cache HostCapabilities."""
        if self._probe_factory is Probe and not sys.platform.startswith("linux"):
            return self._capabilities
        try:
            async with self._probe_lock:
                self._capabilities = await asyncio.to_thread(self._probe_host_sync)
        except _PROBE_ERRORS as exc:
            logger.warning("Host sensor inventory unavailable: %s", exc)
        return self._capabilities

    async def check_knp_health(self) -> KnpHealthInfo:
        """Probe KNP /health via PredictorRouter to keep connectivity state in sync."""
        if self._predictor is None:
            return KnpHealthInfo(connected=False)
        timeout_s = min(self._config.knp_timeout_s, KNP_HEALTH_PROBE_TIMEOUT_S)
        return await self._predictor.check_health(timeout_s=timeout_s)

    def resolve_active_model(
        self,
        session_state: SessionStateOut | None,
        knp_status: KnpHealthInfo,
    ) -> tuple[ModelIdEnum, str | None]:
        """Determine the active forecasting model and version consistently."""
        if session_state is not None and session_state.session_id is not None:
            active = session_state.active_model
            default_version = (
                knp_status.model_version
                if active is ModelIdEnum.KNP_SNN
                else PERSISTENCE_MODEL_VERSION
            )
            return active, session_state.model_version or default_version

        if knp_status.connected:
            return ModelIdEnum.KNP_SNN, knp_status.model_version
        return ModelIdEnum.PERSISTENCE, PERSISTENCE_MODEL_VERSION

    def build_health(
        self,
        *,
        session_state: SessionStateOut | None = None,
        knp_status: KnpHealthInfo | None = None,
        uptime_s: float | None = None,
        version: str = APP_VERSION,
    ) -> HealthCheckResponse:
        """Construct HealthCheckResponse with guaranteed non-null gpu_backend."""
        resolved_knp = knp_status or KnpHealthInfo()
        active_model, model_version = self.resolve_active_model(
            session_state,
            resolved_knp,
        )
        gpu_backend = (
            session_state.device.gpu_backend
            if session_state is not None and session_state.session_id is not None
            else self._capabilities.gpu_backend
        ) or GpuBackendEnum.NONE
        resolved_uptime = (
            round(max(0.0, uptime_s), UPTIME_PRECISION)
            if uptime_s is not None
            else self.uptime_s
        )
        return HealthCheckResponse(
            status="ok" if resolved_knp.connected else "degraded",
            version=version,
            uptime_s=resolved_uptime,
            knp_connected=resolved_knp.connected,
            knp_status="online" if resolved_knp.connected else "offline",
            knp_latency_ms=resolved_knp.latency_ms,
            active_model=active_model,
            model_version=model_version,
            live_sensors_available=self._capabilities.has_cpu_sensor,
            gpu_backend=gpu_backend,
        )

    def build_system_info(
        self,
        *,
        session_state: SessionStateOut | None = None,
        recordings: RecordingRepository | Sequence[RecordingOut] | None = None,
        fields_available: Sequence[str] | None = None,
        hardware_thresholds: ThresholdsOut | None = None,
    ) -> SystemInfoResponse:
        device = (
            session_state.device.model_copy()
            if session_state is not None
            else self._capabilities.device.model_copy()
        )
        resolved_thresholds = (
            hardware_thresholds.model_copy()
            if hardware_thresholds is not None
            else ThresholdsOut().apply_hardware_overrides(
                self._capabilities.hardware_thresholds
            )
        )
        resolved_fields = (
            list(fields_available)
            if fields_available is not None
            else list(self._capabilities.fields_available)
        )
        return SystemInfoResponse(
            device=device,
            hardware_thresholds=resolved_thresholds,
            fields_available=resolved_fields,
            supported_import_sources=[
                *_BUILTIN_IMPORT_SOURCES,
                *default_registry.names(),
            ],
            available_recordings=self._resolve_recordings(recordings),
        )

    def build_models_list(
        self,
        *,
        session_state: SessionStateOut | None = None,
        knp_status: KnpHealthInfo | None = None,
    ) -> ModelsListResponse:
        resolved_knp = knp_status or KnpHealthInfo()
        active_model, _ = self.resolve_active_model(session_state, resolved_knp)
        items = [
            ModelStatusOut(
                id=ModelIdEnum.PERSISTENCE,
                name=_PERSISTENCE_MODEL_NAME,
                available=True,
                active=active_model is ModelIdEnum.PERSISTENCE,
                version=PERSISTENCE_MODEL_VERSION,
                endpoint=None,
                description=_PERSISTENCE_DESCRIPTION,
            ),
            ModelStatusOut(
                id=ModelIdEnum.KNP_SNN,
                name=_KNP_MODEL_NAME,
                available=resolved_knp.connected,
                active=active_model is ModelIdEnum.KNP_SNN,
                version=resolved_knp.model_version,
                endpoint=f"{self._config.knp_base_url}{KNP_PREDICT_PATH}",
                description=_KNP_DESCRIPTION,
            ),
        ]
        return ModelsListResponse(active_model=active_model, items=items)

    def _default_capabilities(self) -> HostCapabilities:
        return HostCapabilities(
            device=DeviceInfoOut.default_unknown(
                device_id=DEFAULT_DEVICE_ID,
                timezone=self._config.default_timezone,
            ),
            has_cpu_sensor=_quick_cpu_sensor_available(self._probe_factory),
            gpu_backend=GpuBackendEnum.NONE,
            probe_available=False,
        )

    def _probe_host_sync(self) -> HostCapabilities:
        with closing(_instantiate_probe(self._probe_factory)) as probe:
            device = DeviceInfoOut.from_probe(
                probe,
                device_id=DEFAULT_DEVICE_ID,
                timezone=self._config.default_timezone,
            )
            available = tuple(getattr(probe, "available", ()))
            thresholds = extract_hardware_thresholds(getattr(probe, "thresholds", None))
            return HostCapabilities(
                device=device,
                has_cpu_sensor="cpu_temp_c" in available,
                gpu_backend=device.gpu_backend or GpuBackendEnum.NONE,
                probe_available=True,
                fields_available=available,
                hardware_thresholds=thresholds,
            )

    def _resolve_recordings(
        self,
        recordings: RecordingRepository | Sequence[RecordingOut] | None,
    ) -> list[RecordingOut]:
        if isinstance(recordings, RecordingRepository):
            return recordings.list_recordings()
        if recordings is not None:
            return list(recordings)
        if self._recordings is not None:
            return self._recordings.list_recordings()
        return []
