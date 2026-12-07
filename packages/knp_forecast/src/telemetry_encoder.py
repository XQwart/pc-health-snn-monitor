from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

# Допуск сравнения |Δ| с порогом дельты, относительно порога.
# Метрики, записанные как float32 и прочитанные как float64 (ambient, pcie,
# ps0_output_volta), дают дельты одного шага датчика с разбросом ~1e-6:
# для шага 0.2 — 0.19999886, 0.19999981, 0.20000076. Порог-квантиль попадает
# на верхний вариант, и без допуска около четверти реальных шагов
# кодировались бы как отсутствие изменения.
DELTA_RELATIVE_TOLERANCE = 1e-4


@dataclass(frozen=True, slots=True)
class MetricCode:
    name: str
    centers: tuple[float, ...]
    delta_thresholds: tuple[float, ...]

    def __post_init__(self) -> None:
        centers = tuple(float(c) for c in self.centers)
        thresholds = tuple(float(t) for t in self.delta_thresholds)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "delta_thresholds", thresholds)

        if not centers:
            raise ValueError(f"{self.name}: нужен хотя бы один центр")
        if not all(math.isfinite(v) for v in centers + thresholds):
            raise ValueError(
                f"{self.name}: центры и пороги должны быть конечными числами"
            )
        if any(b <= a for a, b in zip(centers, centers[1:])):
            raise ValueError(f"{self.name}: центры должны строго возрастать")
        if any(t <= 0 for t in thresholds):
            raise ValueError(f"{self.name}: пороги дельты должны быть > 0")
        if any(b < a for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError(f"{self.name}: пороги дельты должны не убывать")

    @property
    def size(self) -> int:
        return len(self.centers) + 2 * len(self.delta_thresholds)


class TelemetryEncoder:
    def __init__(
        self,
        codes: Sequence[MetricCode],
        field_radius: float = 0.75,
        delta_tolerance: float = DELTA_RELATIVE_TOLERANCE,
    ) -> None:
        if not codes:
            raise ValueError("нужна хотя бы одна метрика")

        names = [code.name for code in codes]
        if len(set(names)) != len(names):
            raise ValueError(f"метрики повторяются: {names}")

        if not 0.5 < field_radius < 1.0:
            raise ValueError("field_radius должен быть строго между 0.5 и 1")
        if not 0 <= delta_tolerance < 1:
            raise ValueError("delta_tolerance должен лежать в [0, 1)")

        self.codes = tuple(codes)
        self.field_radius = float(field_radius)
        self.delta_tolerance = float(delta_tolerance)
        self._offsets = []
        offset = 0
        for code in self.codes:
            self._offsets.append(offset)
            offset += code.size
        self.n_inputs = offset
        self._previous: dict[str, float | None] = {}

    @classmethod
    def fit(
        cls,
        segments: Iterable[Mapping[str, ArrayLike]],
        metrics: Sequence[str],
        n_level_neurons: int = 16,
        delta_quantiles: Sequence[float] = (0.5, 0.8, 0.95),
        field_radius: float = 0.75,
    ) -> TelemetryEncoder:
        if n_level_neurons < 1:
            raise ValueError("n_level_neurons должен быть >= 1")
        if any(not 0 < q < 1 for q in delta_quantiles):
            raise ValueError("delta_quantiles должны лежать в (0, 1)")
        if any(b <= a for a, b in zip(delta_quantiles, delta_quantiles[1:])):
            raise ValueError("delta_quantiles должны строго возрастать")
        if isinstance(segments, Mapping) or hasattr(segments, "columns"):
            raise TypeError("segments — список сегментов: передайте [table], а не table")
        segments = list(segments)
        if not segments:
            raise ValueError("нужен хотя бы один сегмент")

        levels = (np.arange(n_level_neurons) + 0.5) / n_level_neurons
        codes = []
        for metric in metrics:
            series = [np.asarray(s[metric], dtype=np.float64) for s in segments]
            # Дельта с соседом-пропуском (NaN/inf) нефинитна и отбрасывается:
            # пропуск разрывает ряд так же, как в encode.
            with np.errstate(invalid="ignore"):  # inf - inf
                deltas = np.abs(np.concatenate([np.diff(x) for x in series]))
            values = np.concatenate(series)
            values = values[np.isfinite(values)]
            deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
            if not values.size:
                raise ValueError(f"{metric}: в обучающей выборке нет значений")
            if not deltas.size:
                raise ValueError(f"{metric}: в обучающей выборке значение не меняется")

            centers = np.unique(np.quantile(values, levels))
            thresholds = np.quantile(deltas, delta_quantiles)
            codes.append(
                MetricCode(metric, tuple(centers.tolist()), tuple(thresholds.tolist()))
            )

        return cls(codes, field_radius)

    def encode(self, sample: Mapping[str, Any]) -> list[int]:
        spikes: list[int] = []
        for code, offset in zip(self.codes, self._offsets):
            value = _as_finite(sample.get(code.name))
            if value is None:
                self._previous[code.name] = None
                continue

            spikes.extend(offset + i for i in self._level_neurons(code, value))
            previous = self._previous.get(code.name)
            if previous is not None:
                spikes.extend(
                    offset + i for i in self._delta_neurons(code, value - previous)
                )
            self._previous[code.name] = value
        return spikes

    def reset(self) -> None:
        self._previous.clear()

    def labels(self) -> list[str]:
        result = []
        for code in self.codes:
            result += [f"{code.name}:level@{c:.4g}" for c in code.centers]
            result += [f"{code.name}:up>={t:.4g}" for t in code.delta_thresholds]
            result += [f"{code.name}:down>={t:.4g}" for t in code.delta_thresholds]
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_radius": self.field_radius,
            "delta_tolerance": self.delta_tolerance,
            "metrics": [
                {
                    "name": code.name,
                    "centers": list(code.centers),
                    "delta_thresholds": list(code.delta_thresholds),
                }
                for code in self.codes
            ],
        }

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> TelemetryEncoder:
        codes = [
            MetricCode(m["name"], tuple(m["centers"]), tuple(m["delta_thresholds"]))
            for m in params["metrics"]
        ]
        # Файлы без delta_tolerance сохранены до исправления порогов дельты:
        # они загружаются со старым поведением (сравнение без допуска).
        return cls(codes, params["field_radius"], params.get("delta_tolerance", 0.0))

    def _level_neurons(self, code: MetricCode, value: float) -> list[int]:
        centers = code.centers
        value = min(max(value, centers[0]), centers[-1])
        j = bisect.bisect_right(centers, value) - 1
        if j == len(centers) - 1:
            return [j]

        reach = self.field_radius * (centers[j + 1] - centers[j])
        active = []
        if value <= centers[j] + reach:
            active.append(j)
        if value >= centers[j + 1] - reach:
            active.append(j + 1)
        return active

    def _delta_neurons(self, code: MetricCode, delta: float) -> list[int]:
        n_level = len(code.centers)
        n_delta = len(code.delta_thresholds)
        base = n_level if delta > 0 else n_level + n_delta
        magnitude = abs(delta)
        scale = 1.0 - self.delta_tolerance
        return [
            base + i
            for i, t in enumerate(code.delta_thresholds)
            if magnitude >= t * scale
        ]


def _as_finite(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None
