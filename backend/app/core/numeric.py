from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .constants import MAX_REPLAY_SPEED, MIN_REPLAY_SPEED


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def sanitize_finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): sanitize_finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize_finite(item) for item in value]
    return value


def validate_replay_speed(
    speed: float,
    *,
    error_cls: type[Exception] = ValueError,
) -> float:
    numeric = finite_float(speed)
    if numeric is None or numeric < MIN_REPLAY_SPEED or numeric > MAX_REPLAY_SPEED:
        raise error_cls(
            f"Скорость воспроизведения должна быть в диапазоне "
            f"[{MIN_REPLAY_SPEED}, {MAX_REPLAY_SPEED}]."
        )
    return numeric
