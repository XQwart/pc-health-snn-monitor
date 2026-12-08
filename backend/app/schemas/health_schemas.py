from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, FiniteFloat

from ..core.constants import DEFAULT_DEVICE_ID, DEFAULT_TIMEZONE
from ..core.numeric import finite_float
from .common_schemas import GpuBackendEnum, ModelIdEnum, ResponseModel
from .recording_metadata import RecordingMetadata
from .threshold_schemas import ThresholdsOut

_NVML_ALIASES = frozenset({"nvml", "nvidia"})
_AMDGPU_ALIASES = frozenset({"amdgpu", "amd", "radeon"})


@dataclass(frozen=True, slots=True)
class _DeviceContext:
    device_id: str
    timezone: str
    admin_rights: bool
    gpu_backend: GpuBackendEnum


def _clean_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _clean_ram_gb(value: Any) -> float | None:
    numeric = finite_float(value)
    return numeric if numeric is not None and numeric > 0 else None


def infer_gpu_backend(
    explicit: str | GpuBackendEnum | None = None,
    *,
    gpu_name: str | None = None,
    fields_available: Iterable[str] | None = None,
) -> GpuBackendEnum:
    """Resolve a non-null GPU backend, avoiding 'none' when GPU data exists."""
    fields_list = list(fields_available) if fields_available is not None else None
    has_gpu_fields = any(f.startswith("gpu_") for f in (fields_list or ()))
    cleaned_gpu = _clean_optional_str(gpu_name)
    has_gpu_signal = bool(cleaned_gpu) or has_gpu_fields

    parsed = _parse_gpu_backend(explicit)
    if parsed in (GpuBackendEnum.NVML, GpuBackendEnum.AMDGPU):
        if fields_list is not None and not has_gpu_signal:
            return GpuBackendEnum.NONE
        return parsed

    if not has_gpu_signal:
        return GpuBackendEnum.NONE

    lowered = (cleaned_gpu or "").lower()
    if "amd" in lowered or "radeon" in lowered:
        return GpuBackendEnum.AMDGPU
    return GpuBackendEnum.NVML


def _parse_gpu_backend(
    value: str | GpuBackendEnum | None,
) -> GpuBackendEnum | None:
    if isinstance(value, GpuBackendEnum):
        return value
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in _NVML_ALIASES:
        return GpuBackendEnum.NVML
    if normalized in _AMDGPU_ALIASES:
        return GpuBackendEnum.AMDGPU
    if normalized == GpuBackendEnum.NONE.value:
        return GpuBackendEnum.NONE
    return None


def _extract_metadata_parts(
    meta: RecordingMetadata | Mapping[str, Any] | None,
) -> tuple[dict[str, Any], str | None, bool, str | None, list[str] | None]:
    if meta is None:
        return {}, None, False, None, None
    if isinstance(meta, RecordingMetadata):
        return (
            dict(meta.device),
            meta.conditions.source_timezone,
            bool(meta.admin_rights) if meta.admin_rights is not None else False,
            meta.recording.gpu_backend,
            list(meta.fields_available),
        )
    device = meta.get("device") if isinstance(meta.get("device"), Mapping) else {}
    conditions = (
        meta.get("conditions") if isinstance(meta.get("conditions"), Mapping) else {}
    )
    recording = (
        meta.get("recording") if isinstance(meta.get("recording"), Mapping) else {}
    )
    fields = meta.get("fields_available")
    return (
        dict(device),
        _clean_optional_str(conditions.get("source_timezone")),
        bool(meta.get("admin_rights")),
        _clean_optional_str(recording.get("gpu_backend")),
        list(fields) if isinstance(fields, list) else None,
    )


class DeviceInfoOut(ResponseModel):
    device_id: str = DEFAULT_DEVICE_ID
    device_type: str | None = None
    model: str | None = None
    cpu: str | None = None
    gpu: str | None = None
    ram_gb: FiniteFloat | None = None
    os: str | None = None
    kernel: str | None = None
    timezone: str = DEFAULT_TIMEZONE
    admin_rights: bool = False
    gpu_backend: GpuBackendEnum = GpuBackendEnum.NONE

    @classmethod
    def _from_raw_device(
        cls,
        raw_device: Mapping[str, Any],
        ctx: _DeviceContext,
    ) -> DeviceInfoOut:
        return cls(
            device_id=ctx.device_id,
            device_type=_clean_optional_str(
                raw_device.get("device_type") or raw_device.get("type")
            ),
            model=_clean_optional_str(raw_device.get("model")),
            cpu=_clean_optional_str(raw_device.get("cpu")),
            gpu=_clean_optional_str(raw_device.get("gpu")),
            ram_gb=_clean_ram_gb(raw_device.get("ram_gb")),
            os=_clean_optional_str(raw_device.get("os")),
            kernel=_clean_optional_str(raw_device.get("kernel")),
            timezone=ctx.timezone,
            admin_rights=ctx.admin_rights,
            gpu_backend=ctx.gpu_backend,
        )

    @classmethod
    def from_metadata(
        cls,
        meta: RecordingMetadata | Mapping[str, Any] | None = None,
        *,
        device_id: str = DEFAULT_DEVICE_ID,
        fields_available: Iterable[str] | None = None,
        default_timezone: str = DEFAULT_TIMEZONE,
    ) -> DeviceInfoOut:
        """Build DeviceInfoOut from sidecar metadata with safe GPU backend inference."""
        raw_device, meta_tz, admin_rights, explicit_backend, meta_fields = (
            _extract_metadata_parts(meta)
        )
        effective_fields = (
            list(fields_available) if fields_available is not None else meta_fields
        )
        backend = infer_gpu_backend(
            explicit_backend,
            gpu_name=_clean_optional_str(raw_device.get("gpu")),
            fields_available=effective_fields,
        )
        ctx = _DeviceContext(
            device_id=device_id,
            timezone=meta_tz or default_timezone,
            admin_rights=admin_rights,
            gpu_backend=backend,
        )
        return cls._from_raw_device(raw_device, ctx)

    @classmethod
    def from_probe(
        cls,
        probe: Any,
        *,
        device_id: str = DEFAULT_DEVICE_ID,
        timezone: str = DEFAULT_TIMEZONE,
        model_override: str | None = None,
    ) -> DeviceInfoOut:
        """Build DeviceInfoOut from a Linux telemetry Probe instance."""
        raw = (
            probe.device(model=model_override)
            if model_override is not None
            else probe.device()
        )
        backend = infer_gpu_backend(
            getattr(probe, "gpu_backend", None),
            gpu_name=_clean_optional_str(raw.get("gpu")),
            fields_available=getattr(probe, "available", None),
        )
        ctx = _DeviceContext(
            device_id=device_id,
            timezone=timezone,
            admin_rights=bool(getattr(probe, "admin_rights", False)),
            gpu_backend=backend,
        )
        return cls._from_raw_device(raw, ctx)

    @classmethod
    def default_unknown(
        cls,
        device_id: str = DEFAULT_DEVICE_ID,
        *,
        timezone: str = DEFAULT_TIMEZONE,
    ) -> DeviceInfoOut:
        return cls(
            device_id=device_id,
            timezone=timezone,
            admin_rights=False,
            gpu_backend=GpuBackendEnum.NONE,
        )


class RecordingOut(ResponseModel):
    file_id: str
    filename: str
    device_id: str
    rows: int = Field(ge=0)
    duration_s: int = Field(ge=0)
    step_s: int = Field(ge=1)
    has_gpu: bool
    has_meta: bool
    source_tool: str | None = None


class SystemInfoResponse(ResponseModel):
    device: DeviceInfoOut
    hardware_thresholds: ThresholdsOut
    fields_available: list[str]
    supported_import_sources: list[str]
    available_recordings: list[RecordingOut]


class HealthCheckResponse(ResponseModel):
    status: Literal["ok", "degraded"]
    version: str
    uptime_s: FiniteFloat = Field(ge=0.0)
    knp_connected: bool
    knp_status: Literal["online", "offline"]
    knp_latency_ms: FiniteFloat | None = Field(default=None, ge=0.0)
    active_model: ModelIdEnum
    model_version: str | None = None
    live_sensors_available: bool
    gpu_backend: GpuBackendEnum = GpuBackendEnum.NONE


HealthResponse = HealthCheckResponse


class ModelStatusOut(ResponseModel):
    id: ModelIdEnum
    name: str
    available: bool
    active: bool
    version: str | None = None
    endpoint: str | None = None
    description: str


class ModelsListResponse(ResponseModel):
    active_model: ModelIdEnum
    items: list[ModelStatusOut]
