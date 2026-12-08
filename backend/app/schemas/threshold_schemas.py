from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from .common_schemas import RequestModel


class ThresholdPatch(RequestModel):
    cpu_warn_c: FiniteFloat | None = None
    cpu_crit_c: FiniteFloat | None = None
    gpu_warn_c: FiniteFloat | None = None
    gpu_crit_c: FiniteFloat | None = None
    gpu_power_limit_w: Annotated[FiniteFloat, Field(gt=0)] | None = None
    deviation_cpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    deviation_gpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    deviation_sigma_k: Annotated[FiniteFloat, Field(gt=0)] = 3
    consecutive_minutes: int = Field(default=3, ge=1)
    gpu_rule: Literal["base", "refined"] = "refined"
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None


class ThresholdsOut(ThresholdPatch):
    """Full effective configuration returned in snapshots and reports."""
