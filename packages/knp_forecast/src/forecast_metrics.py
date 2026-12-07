"""Ошибки численного прогноза и качество выходных спайков.

Ошибка прогноза value(t+1) = value(t) + Δ̂ равна ошибке Δ̂, поэтому метрики
считаются по дельтам. Базовый прогноз — «ничего не изменится» (Δ̂ = 0).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence

import numpy as np


def error_rows(metrics: Sequence[str], true: np.ndarray, pred: np.ndarray) -> list[dict]:
    """По каждой метрике: MAE и RMSE модели и базового прогноза Δ̂ = 0."""
    true, pred = np.asarray(true, np.float64), np.asarray(pred, np.float64)
    if true.shape != pred.shape or true.shape[1] != len(metrics):
        raise ValueError("формы истинных и предсказанных дельт не совпадают")
    err = pred - true
    mae = np.abs(err).mean(axis=0)
    rmse = np.sqrt((err**2).mean(axis=0))
    mae0 = np.abs(true).mean(axis=0)
    rmse0 = np.sqrt((true**2).mean(axis=0))
    rows = []
    for j, name in enumerate(metrics):
        rows.append(
            {
                "metric": name,
                "mae": mae[j],
                "rmse": rmse[j],
                "mae_zero": mae0[j],
                "rmse_zero": rmse0[j],
                # < 1 — лучше базового прогноза; NaN, если метрика не менялась
                "mae_ratio": mae[j] / mae0[j] if mae0[j] > 0 else np.nan,
                "rmse_ratio": rmse[j] / rmse0[j] if rmse0[j] > 0 else np.nan,
                "changed_share": float(np.mean(true[:, j] != 0)),
                "predicted_change_share": float(np.mean(pred[:, j] != 0)),
            }
        )
    return rows


def mean_mae_ratio(true: np.ndarray, pred: np.ndarray) -> float:
    """Средний по метрикам MAE / MAE(Δ̂ = 0); метрики без изменений пропускаются."""
    true, pred = np.asarray(true, np.float64), np.asarray(pred, np.float64)
    mae = np.abs(pred - true).mean(axis=0)
    mae0 = np.abs(true).mean(axis=0)
    mask = mae0 > 0
    if not mask.any():
        raise ValueError("ни одна метрика не менялась")
    return float(np.mean(mae[mask] / mae0[mask]))


def summary(rows: list[dict]) -> dict:
    ratios = np.array([r["mae_ratio"] for r in rows], dtype=np.float64)
    finite = ratios[np.isfinite(ratios)]
    return {
        "metrics": len(rows),
        "mean_mae_ratio": float(finite.mean()),
        "median_mae_ratio": float(np.median(finite)),
        "metrics_better_than_zero": int(np.sum(finite < 1)),
        "metrics_worse_than_zero": int(np.sum(finite > 1)),
    }


def spike_rows(labels: Sequence[str], true: np.ndarray, pred: np.ndarray) -> list[dict]:
    """По каждому выходному нейрону: частоты спайков, precision, recall, F1."""
    true, pred = np.asarray(true, np.bool_), np.asarray(pred, np.bool_)
    tp = (true & pred).sum(axis=0)
    fp = (~true & pred).sum(axis=0)
    fn = (true & ~pred).sum(axis=0)
    rows = []
    for k, label in enumerate(labels):
        precision = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else np.nan
        recall = tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else np.nan
        f1 = 2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) if tp[k] + fp[k] + fn[k] else np.nan
        rows.append(
            {
                "neuron": label,
                "target_rate": float(true[:, k].mean()),
                "spike_rate": float(pred[:, k].mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def write_csv(path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        return "" if not np.isfinite(value) else f"{float(value):.6g}"
    if isinstance(value, np.integer):
        return int(value)
    return value
