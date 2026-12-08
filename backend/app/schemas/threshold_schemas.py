from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any

from pydantic import Field, FiniteFloat

from ..core.constants import (
    DEFAULT_CONSECUTIVE_MINUTES,
    DEFAULT_CPU_CRIT_C,
    DEFAULT_CPU_WARN_C,
    DEFAULT_DEVIATION_SIGMA_K,
    HARDWARE_THRESHOLD_KEYS,
)
from ..exceptions.base_exceptions import BadRequestError
from .common_schemas import RequestModel, ResponseModel

_NON_NULLABLE_PATCH_KEYS = frozenset(
    {"deviation_sigma_k", "consecutive_minutes", "gpu_rule"}
)


class GpuRuleEnum(StrEnum):
    REFINED = "refined"
    BASE = "base"


class ThresholdsUpdateRequest(RequestModel):
    cpu_warn_c: FiniteFloat | None = None
    cpu_crit_c: FiniteFloat | None = None
    gpu_warn_c: FiniteFloat | None = None
    gpu_crit_c: FiniteFloat | None = None
    gpu_power_limit_w: Annotated[FiniteFloat, Field(gt=0)] | None = None
    deviation_sigma_k: Annotated[FiniteFloat, Field(gt=0)] | None = None
    deviation_cpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    deviation_gpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    consecutive_minutes: Annotated[int, Field(ge=1)] | None = None
    gpu_rule: GpuRuleEnum | None = None
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None


class ThresholdsOut(ResponseModel):
    cpu_warn_c: FiniteFloat | None = DEFAULT_CPU_WARN_C
    cpu_crit_c: FiniteFloat | None = DEFAULT_CPU_CRIT_C
    gpu_warn_c: FiniteFloat | None = None
    gpu_crit_c: FiniteFloat | None = None
    gpu_power_limit_w: Annotated[FiniteFloat, Field(gt=0)] | None = None
    deviation_sigma_k: Annotated[FiniteFloat, Field(gt=0)] = DEFAULT_DEVIATION_SIGMA_K
    deviation_cpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    deviation_gpu_c: Annotated[FiniteFloat, Field(ge=0)] | None = None
    consecutive_minutes: int = Field(default=DEFAULT_CONSECUTIVE_MINUTES, ge=1)
    gpu_rule: GpuRuleEnum = GpuRuleEnum.REFINED
    t_base_cpu_c: FiniteFloat | None = None
    t_base_gpu_c: FiniteFloat | None = None

    def apply_hardware_overrides(
        self, overrides: Mapping[str, Any] | None
    ) -> ThresholdsOut:
        """Apply non-null hardware limits without clearing CPU defaults."""
        if not overrides:
            return self.model_copy()
        updates = {
            key: overrides[key]
            for key in HARDWARE_THRESHOLD_KEYS
            if key in overrides and overrides[key] is not None
        }
        return self.model_copy(update=updates) if updates else self.model_copy()

    def apply_patch(self, patch: ThresholdsUpdateRequest) -> ThresholdsOut:
        """Merge a partial patch and enforce warn < crit invariants."""
        updates: dict[str, Any] = {}
        for field_name in patch.model_fields_set:
            value = getattr(patch, field_name)
            if field_name in _NON_NULLABLE_PATCH_KEYS and value is None:
                raise BadRequestError(
                    f"Параметр '{field_name}' не может быть пустым."
                )
            updates[field_name] = value

        merged = self.model_copy(update=updates)
        _validate_threshold_pair(merged.cpu_warn_c, merged.cpu_crit_c, "CPU")
        _validate_threshold_pair(merged.gpu_warn_c, merged.gpu_crit_c, "GPU")
        return merged


def _validate_threshold_pair(
    warn_c: float | None, crit_c: float | None, label: str
) -> None:
    if warn_c is not None and crit_c is not None and warn_c >= crit_c:
        raise BadRequestError(
            f"Порог предупреждения {label} ({warn_c} °C) должен быть строго ниже "
            f"критического ({crit_c} °C)."
        )
