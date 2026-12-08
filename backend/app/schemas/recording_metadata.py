from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from ..core.constants import SCHEMA_VERSION


class RecorderMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    third_party_tool: str | None = None


class RecordingConditions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_timezone: str | None = None


class RecordingDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gpu_backend: str | None = None


class HardwareThresholdsMeta(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    cpu_warn_c: FiniteFloat | None = None
    cpu_crit_c: FiniteFloat | None = None
    gpu_warn_c: FiniteFloat | None = None
    gpu_crit_c: FiniteFloat | None = None
    gpu_power_limit_w: Annotated[FiniteFloat, Field(gt=0)] | None = None


class RecordingMetadata(BaseModel):
    """Sidecar .meta.json schema for Unified Format v1.0 recordings."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    format_version: str = SCHEMA_VERSION
    source: str | None = None
    device_id: str | None = None
    step_s: int = 1
    fields_available: list[str]
    device: dict[str, Any] = Field(default_factory=dict)
    admin_rights: bool | None = None
    thresholds: HardwareThresholdsMeta = Field(default_factory=HardwareThresholdsMeta)
    conditions: RecordingConditions = Field(default_factory=RecordingConditions)
    recording: RecordingDetails = Field(default_factory=RecordingDetails)
    recorder: RecorderMetadata = Field(default_factory=RecorderMetadata)

    @field_validator("format_version")
    @classmethod
    def _check_format_version(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"Ожидается format_version='{SCHEMA_VERSION}'")
        return value
