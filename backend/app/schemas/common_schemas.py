from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class ModelIdEnum(StrEnum):
    KNP_SNN = "knp_snn"
    PERSISTENCE = "persistence"


class GpuBackendEnum(StrEnum):
    NVML = "nvml"
    AMDGPU = "amdgpu"
    NONE = "none"


ModelSelection = Literal["auto", "knp_snn", "persistence"]
GpuBackendRequest = Literal["auto", "nvidia", "amd", "none"]
ImportSource = Literal["auto", "unified", "hwinfo", "aida64", "glances", "nvidia_smi"]
TelemetryResolution = Literal["minute", "second"]
ReportFormat = Literal["json", "csv"]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ResponseModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, allow_inf_nan=False)


class ProgressOut(ResponseModel):
    current_row: int = Field(default=0, ge=0)
    total_rows: int | None = Field(default=None, ge=0)
    percent: FiniteFloat | None = Field(default=None, ge=0.0, le=100.0)
    elapsed_s: FiniteFloat = Field(default=0.0, ge=0.0)


class IssueOut(ResponseModel):
    severity: str
    code: str
    message: str
    row_number: int | None = None
    column: str | None = None
