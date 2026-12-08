from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthStatusEnum(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    CALIBRATING = "calibrating"
    UNKNOWN = "unknown"


class EventSeverityEnum(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class HealthAssessmentOut(BaseModel):
    status: HealthStatusEnum = HealthStatusEnum.UNKNOWN
    reasons: list[str] = Field(default_factory=list)
    title: str = "Ожидание измерений"
    description: str = "Запустите мониторинг или воспроизведение записи."
    updated_at: str


class AlertEventOut(BaseModel):
    id: str
    device_id: str
    severity: EventSeverityEnum
    status: Literal["active", "resolved"]
    code: str  # "dev_cpu", "fc_cpu", "crit_cpu_temp", ...
    title: str
    message: str
    started_at: str
    updated_at: str
    ended_at: str | None = None
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)


class EventsListResponse(BaseModel):
    items: list[AlertEventOut]
    total: int
    active_count: int
    limit: int
    offset: int
