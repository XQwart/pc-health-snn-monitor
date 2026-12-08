from pydantic import BaseModel, FiniteFloat

from .threshold_schemas import ThresholdsOut


class Device(BaseModel):
    device_id: str
    device_type: str | None = None
    model: str | None = None
    cpu: str | None = None
    gpu: str | None = None
    ram_gb: FiniteFloat | None = None
    os: str | None = None
    kernel: str | None = None
    timezone: str = "UTC"
    admin_rights: bool | None = None
    gpu_backend: str | None = None


class RecordingItemOut(BaseModel):
    file_id: str
    filename: str
    device_id: str
    rows: int
    duration_s: int
    step_s: int
    has_gpu: bool
    has_meta: bool
    source_tool: str | None


class SystemInfoResponse(BaseModel):
    device: Device
    hardware_thresholds: ThresholdsOut
    fields_available: list[str]
    supported_import_sources: list[str]
    available_recordings: list[RecordingItemOut]


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_s: float
    knp_connected: bool
    knp_status: str
    knp_latency_ms: float | None
    active_model: str
    model_version: str | None
    live_sensors_available: bool
    gpu_backend: str | None


class ModelInfoOut(BaseModel):
    id: str
    name: str
    available: bool
    active: bool
    version: str | None
    endpoint: str | None
    description: str


class ModelsListResponse(BaseModel):
    active_model: str
    items: list[ModelInfoOut]
