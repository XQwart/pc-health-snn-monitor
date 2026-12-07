"""Выходной код сети: знаковый термометр дельты следующей минуты.

Для каждой метрики берутся уникальные пороги дельты энкодера θ1 < … < θK.
Нейрон ``up>=θk`` должен спайковать, если Δ ≥ θk, нейрон ``down>=θk`` — если
Δ ≤ −θk. Тишина всех нейронов метрики означает |Δ| < θ1, то есть «не изменится».

Порядок выходов: метрики в порядке энкодера, внутри метрики сначала
up>=θ1..θK, затем down>=θ1..θK.

Знаковый уровень метрики: +k, если старший сработавший порог роста — θk;
−k для падения; 0 — тишина. Декодер переводит уровень в число: медиану
дельт обучающей выборки с этим уровнем.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from telemetry_encoder import DELTA_RELATIVE_TOLERANCE

# Тот же допуск сравнения с порогом, что у дельта-нейронов энкодера
# (см. DELTA_RELATIVE_TOLERANCE): выходной код совпадает с кодом дельт входа.
RELATIVE_TOLERANCE = DELTA_RELATIVE_TOLERANCE


class DeltaOutputCode:
    def __init__(
        self,
        metrics: Sequence[str],
        thresholds: Sequence[Sequence[float]],
        values: Sequence[Sequence[float]] | None = None,
    ) -> None:
        if len(metrics) != len(thresholds):
            raise ValueError("число метрик и наборов порогов не совпадает")
        if len(set(metrics)) != len(metrics):
            raise ValueError("метрики повторяются")
        self.metrics = tuple(metrics)
        self.thresholds = tuple(tuple(float(t) for t in ts) for ts in thresholds)
        for name, ts in zip(self.metrics, self.thresholds):
            if not ts:
                raise ValueError(f"{name}: нужен хотя бы один порог")
            if any(t <= 0 or not np.isfinite(t) for t in ts):
                raise ValueError(f"{name}: пороги должны быть конечными и > 0")
            if any(b <= a for a, b in zip(ts, ts[1:])):
                raise ValueError(f"{name}: пороги должны строго возрастать")

        self._offsets = []
        offset = 0
        for ts in self.thresholds:
            self._offsets.append(offset)
            offset += 2 * len(ts)
        self.n_outputs = offset

        self.values: tuple[tuple[float, ...], ...] | None = None
        if values is not None:
            self._set_values(values)

    @classmethod
    def from_encoder(cls, encoder: Any) -> DeltaOutputCode:
        """Пороги — уникальные пороги дельты энкодера каждой метрики."""
        metrics = [code.name for code in encoder.codes]
        thresholds = [sorted(set(code.delta_thresholds)) for code in encoder.codes]
        return cls(metrics, thresholds)

    # --- кодирование ---------------------------------------------------------

    def levels(self, deltas: ArrayLike) -> np.ndarray:
        """Знаковые уровни (n, M): +k при Δ ≥ θk, −k при Δ ≤ −θk, иначе 0."""
        deltas = self._check_deltas(deltas)
        result = np.zeros(deltas.shape, dtype=np.int16)
        for j, ts in enumerate(self.thresholds):
            d = deltas[:, j]
            for k, t in enumerate(ts, start=1):
                reach = t * (1.0 - RELATIVE_TOLERANCE)
                result[d >= reach, j] = k
                result[d <= -reach, j] = -k
        return result

    def targets(self, deltas: ArrayLike) -> np.ndarray:
        """Целевые спайки (n, n_outputs): термометр знакового уровня."""
        return self.levels_to_spikes(self.levels(deltas))

    def levels_to_spikes(self, levels: np.ndarray) -> np.ndarray:
        levels = np.asarray(levels)
        spikes = np.zeros((levels.shape[0], self.n_outputs), dtype=np.bool_)
        for j, (ts, offset) in enumerate(zip(self.thresholds, self._offsets)):
            n = len(ts)
            ks = np.arange(1, n + 1)
            spikes[:, offset : offset + n] = levels[:, j : j + 1] >= ks
            spikes[:, offset + n : offset + 2 * n] = levels[:, j : j + 1] <= -ks
        return spikes

    # --- декодирование -------------------------------------------------------

    def decode_levels(self, spikes: ArrayLike) -> np.ndarray:
        """Знаковые уровни по выходным спайкам.

        В каждом направлении берётся старший сработавший порог (термометр
        не обязан быть согласованным). Если сработали оба направления,
        побеждает больший уровень; при равенстве — 0.
        """
        spikes = np.asarray(spikes, dtype=np.bool_)
        if spikes.ndim != 2 or spikes.shape[1] != self.n_outputs:
            raise ValueError(f"ожидались спайки формы (n, {self.n_outputs})")
        result = np.zeros((spikes.shape[0], len(self.metrics)), dtype=np.int16)
        for j, (ts, offset) in enumerate(zip(self.thresholds, self._offsets)):
            n = len(ts)
            up = _highest(spikes[:, offset : offset + n])
            down = _highest(spikes[:, offset + n : offset + 2 * n])
            result[:, j] = np.where(up > down, up, np.where(down > up, -down, 0))
        return result

    def decode(self, spikes: ArrayLike) -> np.ndarray:
        """Численный прогноз дельты (n, M) по выходным спайкам."""
        return self.level_values(self.decode_levels(spikes))

    def level_values(self, levels: np.ndarray) -> np.ndarray:
        if self.values is None:
            raise RuntimeError("значения уровней не заданы: вызовите fit_values")
        result = np.empty(levels.shape, dtype=np.float64)
        for j, (ts, vals) in enumerate(zip(self.thresholds, self.values)):
            # values[j][level + K] — значение уровня level ∈ [−K, K]
            result[:, j] = np.asarray(vals)[levels[:, j] + len(ts)]
        return result

    def fit_values(self, deltas: ArrayLike) -> DeltaOutputCode:
        """Значение каждого уровня — медиана дельт с этим уровнем (минимум MAE)."""
        deltas = self._check_deltas(deltas)
        levels = self.levels(deltas)
        values = []
        for j, ts in enumerate(self.thresholds):
            n = len(ts)
            row = []
            for level in range(-n, n + 1):
                d = deltas[levels[:, j] == level, j]
                if d.size:
                    row.append(float(np.median(d)))
                else:  # уровень не встретился: берём его порог
                    row.append(float(np.sign(level) * ts[abs(level) - 1]) if level else 0.0)
            values.append(row)
        self._set_values(values)
        return self

    # --- служебное -----------------------------------------------------------

    def labels(self) -> list[str]:
        result = []
        for name, ts in zip(self.metrics, self.thresholds):
            result += [f"{name}:up>={t:.4g}" for t in ts]
            result += [f"{name}:down>={t:.4g}" for t in ts]
        return result

    def metric_of_output(self) -> np.ndarray:
        """Индекс метрики для каждого выходного нейрона."""
        return np.repeat(np.arange(len(self.metrics)), [2 * len(ts) for ts in self.thresholds])

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_tolerance": RELATIVE_TOLERANCE,
            "metrics": [
                {
                    "name": name,
                    "thresholds": list(ts),
                    "values": None if self.values is None else list(self.values[j]),
                }
                for j, (name, ts) in enumerate(zip(self.metrics, self.thresholds))
            ],
        }

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> DeltaOutputCode:
        items = params["metrics"]
        values = [m["values"] for m in items]
        return cls(
            [m["name"] for m in items],
            [m["thresholds"] for m in items],
            None if any(v is None for v in values) else values,
        )

    def _set_values(self, values: Sequence[Sequence[float]]) -> None:
        if len(values) != len(self.metrics):
            raise ValueError("число наборов значений не совпадает с числом метрик")
        for name, ts, vals in zip(self.metrics, self.thresholds, values):
            if len(vals) != 2 * len(ts) + 1:
                raise ValueError(f"{name}: нужно {2 * len(ts) + 1} значений уровней")
        self.values = tuple(tuple(float(v) for v in vals) for vals in values)

    def _check_deltas(self, deltas: ArrayLike) -> np.ndarray:
        deltas = np.asarray(deltas, dtype=np.float64)
        if deltas.ndim != 2 or deltas.shape[1] != len(self.metrics):
            raise ValueError(f"ожидались дельты формы (n, {len(self.metrics)})")
        if not np.all(np.isfinite(deltas)):
            raise ValueError("дельты должны быть конечными")
        return deltas


def _highest(block: np.ndarray) -> np.ndarray:
    """Номер старшего сработавшего порога (1..K) или 0, если тишина."""
    n = block.shape[1]
    return np.where(block.any(axis=1), n - np.argmax(block[:, ::-1], axis=1), 0)
