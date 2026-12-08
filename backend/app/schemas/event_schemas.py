from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field

from ..core.time_utils import utc_now_iso
from .common_schemas import ResponseModel


class AlertCode(StrEnum):
    CRIT_CPU_TEMP = "crit_cpu_temp"
    CRIT_CPU_THROTTLE = "crit_cpu_throttle"
    CRIT_GPU_TEMP = "crit_gpu_temp"
    CRIT_GPU_THROTTLE = "crit_gpu_throttle"
    DEV_CPU = "dev_cpu"
    FC_CPU = "fc_cpu"
    DEV_GPU = "dev_gpu"
    FC_GPU = "fc_gpu"
    CALIBRATION_COMPLETED = "calibration_completed"
    KNP_FALLBACK = "knp_fallback"
    KNP_RECOVERED = "knp_recovered"
    SOURCE_ERROR = "SOURCE_ERROR"


class HealthStatusEnum(StrEnum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    CALIBRATING = "calibrating"
    UNKNOWN = "unknown"


class EventSeverityEnum(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class EventStatusEnum(StrEnum):
    ACTIVE = "active"
    RESOLVED = "resolved"


class HealthAssessmentOut(ResponseModel):
    status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    title: str = "Ожидание измерений"
    description: str = "Запустите мониторинг или воспроизведение записи."
    updated_at: str = Field(default_factory=utc_now_iso)


class AlertEventOut(ResponseModel):
    id: str
    device_id: str
    severity: EventSeverityEnum
    status: EventStatusEnum = EventStatusEnum.ACTIVE
    code: str
    title: str
    message: str
    started_at: str
    updated_at: str
    ended_at: str | None = None
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)


class EventsListResponse(ResponseModel):
    items: list[AlertEventOut]
    total: int = Field(ge=0)
    active_count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
