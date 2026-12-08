"""Данные для прогноза: загрузка train/test, разбиение train, кодирование в спайки.

Пара прогноза (t, t+1): вход — спайки энкодера минуты t, цель — дельта
value(t+1) − value(t). Энкодер, выходной код и значения декодера
подбираются только на fit-части train; val-часть — последние по времени
минуты train — служит для ранней остановки; test используется только
при итоговой оценке.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass(frozen=True)
class Split:
    """Непрерывный минутный участок: значения и дельты к следующей минуте."""

    name: str
    metrics: tuple[str, ...]
    timestamps: np.ndarray  # (T,) int64, мс UTC
    values: np.ndarray  # (T, M) float64, физические единицы
    deltas: np.ndarray  # (T-1, M): deltas[t] = values[t+1] − values[t]

    @property
    def rows(self) -> int:
        return len(self.timestamps)


@dataclass(frozen=True)
class Pairs:
    """Пары прогноза t → t+1 для диапазона минут t."""

    timestamps: np.ndarray  # (n,) время входа t
    spikes: np.ndarray  # (n, n_inputs) uint8, спайки энкодера минуты t
    values: np.ndarray  # (n, M) value(t)
    deltas: np.ndarray  # (n, M) value(t+1) − value(t)

    def __len__(self) -> int:
        return len(self.timestamps)


def load_split(data_dir: str | Path, split: str) -> Split:
    """Читает {split}.parquet и {split}_targets.parquet и проверяет выравнивание."""
    data_dir = Path(data_dir)
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    metrics = tuple(summary["metrics"])
    table = pq.read_table(data_dir / f"{split}.parquet")
    targets = pq.read_table(data_dir / f"{split}_targets.parquet")

    timestamps = _ms(table["timestamp"])
    if np.any(np.diff(timestamps) != 60_000):
        raise ValueError(f"{split}: ожидался непрерывный минутный ряд")
    values = np.column_stack([table[m].to_numpy().astype(np.float64) for m in metrics])
    deltas = np.column_stack([targets[m].to_numpy().astype(np.float64) for m in metrics])
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(deltas))):
        raise ValueError(f"{split}: в данных есть пропуски")
    if not np.array_equal(_ms(targets["timestamp"]), timestamps[:-1]) or not np.array_equal(
        _ms(targets["target_timestamp"]), timestamps[1:]
    ):
        raise ValueError(f"{split}: цели не выровнены по времени со входами")
    if not np.array_equal(deltas, np.diff(values, axis=0)):
        raise ValueError(f"{split}: цели не равны value(t+1) − value(t)")
    return Split(split, metrics, timestamps, values, deltas)


def fit_val_rows(split: Split, val_fraction: float) -> tuple[slice, slice]:
    """Делит строки train по времени: первые минуты — fit, последние — val."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction должен лежать в (0, 1)")
    boundary = split.rows - int(round(split.rows * val_fraction))
    if boundary < 2 or split.rows - boundary < 2:
        raise ValueError("слишком мало строк для разбиения на fit и val")
    return slice(0, boundary), slice(boundary, split.rows)


def rows_as_segment(split: Split, rows: slice) -> dict[str, np.ndarray]:
    """Сегмент для TelemetryEncoder.fit: {метрика: значения строк}."""
    return {m: split.values[rows, j] for j, m in enumerate(split.metrics)}


def encode_split(encoder, split: Split) -> np.ndarray:
    """Спайки энкодера (T, n_inputs) uint8 для всего участка подряд.

    Состояние энкодера сбрасывается в начале участка; на первой минуте
    дельта-нейроны молчат, потому что предыдущего значения нет.
    """
    if tuple(code.name for code in encoder.codes) != split.metrics:
        raise ValueError("порядок метрик энкодера и данных не совпадает")
    encoder.reset()
    spikes = np.zeros((split.rows, encoder.n_inputs), dtype=np.uint8)
    for t in range(split.rows):
        sample = dict(zip(split.metrics, split.values[t].tolist()))
        spikes[t, encoder.encode(sample)] = 1
    encoder.reset()
    return spikes


def make_pairs(split: Split, spikes: np.ndarray, rows: slice) -> Pairs:
    """Пары t → t+1, у которых обе минуты лежат внутри rows.

    Последняя минута диапазона не имеет следующей внутри диапазона и
    в пары не входит; так цель fit-пар никогда не берётся из val.
    """
    start, stop, _ = rows.indices(split.rows)
    t = np.arange(start, stop - 1)
    return Pairs(split.timestamps[t], spikes[t], split.values[t], split.deltas[t])


def _ms(column: pa.ChunkedArray) -> np.ndarray:
    return column.cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()
