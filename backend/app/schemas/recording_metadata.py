"""Fields consumed from a Unified Format sidecar. Producers may add other fields."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .threshold_schemas import ThresholdPatch


class RecorderMetadata(BaseModel):
    name: str | None = None
    third_party_tool: str | None = None


class RecordingConditions(BaseModel):
    source_timezone: str = "UTC"


class RecordingDetails(BaseModel):
    gpu_backend: str | None = None


class HardwareThresholds(ThresholdPatch):
    model_config = ConfigDict(extra="ignore")


class RecordingMetadata(BaseModel):
    format_version: Literal["1.0"] = "1.0"
    source: str | None = None
    device_id: str | None = None
    step_s: int = 1
    fields_available: list[str]
    device: dict = Field(default_factory=dict)
    admin_rights: bool | None = None
    thresholds: HardwareThresholds = Field(default_factory=HardwareThresholds)
    conditions: RecordingConditions = Field(default_factory=RecordingConditions)
    recording: RecordingDetails = Field(default_factory=RecordingDetails)
    recorder: RecorderMetadata = Field(default_factory=RecorderMetadata)
