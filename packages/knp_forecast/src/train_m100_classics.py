"""Воспроизводимое обучение классических и последовательных моделей прогноза ΔT_cpu
на выборке M100 (апрель 2022) по единому CPU-протоколу и экспорт прогнозов в Parquet.

Единый CPU-протокол (согласован с m100_cpu_altai и m100_cpu_hybrid_v2):
- 3 входных сигнала: cpu_temp_rel_c = cpu_temp_c - T_base, cpu_util_pct, mem_used_pct.
- Признаковый вектор длины 9: [x(t), Δx(t), obs_mask(t)] без утечки через границы
  устройств и разрывы минутной сетки.
- Цель: ΔT_cpu(t) = target_cpu_temp_c(t) - cpu_temp_c(t) на t + 1 мин (только при
  наличии обоих исходных замеров внутри одного непрерывного минутного сегмента).
- Калибровка T_base (правило cal-v1):
  - Известные устройства (train/val/test_time): медиана наблюдаемой cpu_temp_c по train.
  - Новые устройства без истории обучения (test_nodes, ПК): медиана наблюдаемых
    значений в отдельном предшествующем калибровочном интервале (30 мин / >= 15
    наблюдений); строки калибровки и граничная пара исключаются из оценки.
- Без подглядывания в test: метрики считаются строго на val.parquet; на test_time,
  test_nodes и записях ПК выполняется только forward-инференс.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _run_hybrid_v2_in_process(run_dir: Path, rel_arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Инференс экспортированной гибридной модели (ONNX-энкодер + симулятор AltAI + декодер)."""
    import onnxruntime as ort
    import altai_hardware as ah
    from m100_hybrid_inputs import cpu_windows

    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    spec = ah.load_altai_spec(run_dir / "altai_spec.npz")
    with np.load(run_dir / "hybrid_host_meta.npz", allow_pickle=False) as f:
        dec_weights = f["dec_weights"].astype(np.float64)
    d_scale = np.asarray(run_meta["d_scale"], dtype=np.float32)
    fill = np.asarray(run_meta["fill"], dtype=np.float32)
    level_scale = np.asarray(run_meta["level_scale"], dtype=np.float32)
    thresholds = np.asarray(run_meta["host_spike_thresholds"], dtype=np.float32)
    window = int(run_meta["window"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(run_meta.get("threads", 2))
    sess = ort.InferenceSession(str(run_dir / "hybrid_host.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    out: list[np.ndarray] = []
    for rel in rel_arrays:
        win = cpu_windows(rel.astype(np.float32), np.arange(len(rel), dtype=np.int64), d_scale, fill, level_scale, window)
        parts = []
        for st in range(0, len(win), 2048):
            en = min(st + 2048, len(win))
            raw = sess.run(["host_features"], {"window_inputs": win[st:en]})[0]
            spikes = (raw[..., None] >= thresholds).reshape(en - st, -1).astype(np.uint8)
            sim_sp, stats = ah.simulate_altai_network(spec, spikes)
            if not stats["within_16bit_potential"]:
                raise RuntimeError(f"{run_dir}: потенциал AltAI вышел за диапазон int16")
            parts.append((sim_sp @ dec_weights).astype(np.float64))
        out.append(np.concatenate(parts))
    return out


def _hybrid_worker_cli() -> None:
    run_dir = Path(sys.argv[2])
    in_npz = Path(sys.argv[3])
    out_npz = Path(sys.argv[4])
    with np.load(in_npz, allow_pickle=False) as f:
        rel_arrays = [f[k] for k in sorted(f.files)]
    preds = _run_hybrid_v2_in_process(run_dir, rel_arrays)
    np.savez_compressed(out_npz, **{f"s{i:06d}": p for i, p in enumerate(preds)})


if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "--hybrid-infer-worker":
    _hybrid_worker_cli()
    raise SystemExit(0)


import joblib  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
UNIFIED_FORMAT_DIR = Path(os.environ.get("UNIFIED_FORMAT_DIR") or ROOT / "unified_format")
if (UNIFIED_FORMAT_DIR / "unified_format.py").exists() and str(UNIFIED_FORMAT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_FORMAT_DIR))
import unified_format as uf  # noqa: E402

CPU_PROTOCOL_FEATURES: tuple[str, ...] = ("cpu_temp_rel_c", "cpu_util_pct", "mem_used_pct")
RAW_SIGNAL_COLS: tuple[str, ...] = ("cpu_temp_c", "cpu_util_pct", "mem_used_pct")
TARGET_NAME: str = "cpu_temp_c"
TARGET_COL: str = "target_cpu_temp_c"

CALIBRATION_RULE_VERSION: str = "cal-v1"
CALIBRATION_WINDOW_MINUTES: int = 30
MIN_CALIBRATION_OBS: int = 15
MINUTE_MS: int = 60_000

DEFAULT_MODEL_VERSION: str = "cpu-classics-m100-2022-04-v1"
DEFAULT_OUTPUT_DIR: Path = Path("runs/m100_cpu_classics_bundle")

PREDICTION_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "target_timestamp",
    "device_id",
    "source",
    "stage",
    "session_id",
    "cpu_temp_c",
    "target_cpu_temp_c",
    "pred_cpu_temp_c",
    "true_delta_cpu_temp_c",
    "pred_delta_cpu_temp_c",
    "gpu_temp_c",
    "target_gpu_temp_c",
    "pred_gpu_temp_c",
    "true_delta_gpu_temp_c",
    "pred_delta_gpu_temp_c",
    "model",
    "model_version",
)

RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)


@dataclass
class TelemetrySegment:
    """Непрерывный 1-минутный участок одной сессии/узла без разрывов сетки."""

    session_id: str
    device_id: str
    source: str
    timestamps_str: tuple[str, ...]
    timestamps_ms: np.ndarray        # (T,) int64 UTC ms
    stages: tuple[str, ...]
    values_raw: np.ndarray           # (T, 3) float64: cpu_temp_c, cpu_util_pct, mem_used_pct
    obs_mask: np.ndarray             # (T, 3) bool
    target_next_cpu: np.ndarray      # (T,) float64, NaN если цели нет
    target_delta_cpu: np.ndarray     # (T,) float64, NaN если нет пары
    target_valid_cpu: np.ndarray     # (T,) bool (последняя минута сегмента всегда False)
    gpu_temp_c: np.ndarray           # (T,) float64 только для метаданных Parquet
    target_gpu_temp_c: np.ndarray    # (T,) float64 только для метаданных Parquet
    t_base_c: float = float("nan")


@dataclass
class PCMinuteSession:
    """Подготовленная 1-минутная сессия ПК до разделения на калибровку и оценку."""

    session_id: str
    device_id: str
    source: str
    role: str                        # "calibration" или "experiment"
    source_label: str
    timestamps_str: tuple[str, ...]
    timestamps_ms: np.ndarray
    stages: tuple[str, ...]
    values_raw: np.ndarray           # (T, 3) float64
    target_next_cpu: np.ndarray      # (T,) float64
    gpu_temp_c: np.ndarray           # (T,) float64
    target_gpu_temp_c: np.ndarray    # (T,) float64
    obs_cpu_temp_raw: np.ndarray     # (T,) bool без ffill (для T_base)
    formatted_rows: list[dict[str, str]]


def _parse_ts_ms(ts_list: list[str]) -> np.ndarray:
    arr = pa.array(ts_list, type=pa.string())
    return arr.cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()


def _fmt_ts_utc(ms: int) -> str:
    t = dt.datetime.fromtimestamp(int(ms) / 1000.0, tz=dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float_col(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.to_numpy(zero_copy_only=False)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if arr.dtype == object:
        for i, v in enumerate(arr):
            if v is not None:
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        out[i] = fv
                except (TypeError, ValueError):
                    pass
    else:
        mask = ~pc.is_null(col).to_numpy(zero_copy_only=False).astype(np.bool_)
        vals = np.asarray(arr, dtype=np.float64)
        valid = mask & np.isfinite(vals)
        out[valid] = vals[valid]
    return out


def _segments_from_arrays(
    session_id: str,
    device_id: str,
    source: str,
    ts_str: list[str],
    ts_ms: np.ndarray,
    stages: list[str],
    vals: np.ndarray,
    tgt_cpu: np.ndarray,
    gpu_temp: np.ndarray,
    tgt_gpu: np.ndarray,
    *,
    t_base_c: float = float("nan"),
) -> list[TelemetrySegment]:
    """Разбивает ряд одного устройства на непрерывные 1-минутные сегменты."""
    if len(ts_ms) == 0:
        return []
    order = np.argsort(ts_ms, kind="stable")
    ts_ms = ts_ms[order]
    ts_str = [ts_str[i] for i in order]
    stages = [stages[i] for i in order]
    vals = vals[order]
    tgt_cpu = tgt_cpu[order]
    gpu_temp = gpu_temp[order]
    tgt_gpu = tgt_gpu[order]

    if len(ts_ms) > 1 and np.any(np.diff(ts_ms) == 0):
        raise ValueError(f"{device_id}: duplicate timestamps in segment {session_id}")

    breaks = np.flatnonzero(np.diff(ts_ms) != MINUTE_MS) + 1
    groups = np.split(np.arange(len(ts_ms)), breaks)
    segs: list[TelemetrySegment] = []
    for k, g in enumerate(groups):
        sub_vals = vals[g].astype(np.float64)
        sub_obs = np.isfinite(sub_vals)
        sub_tgt = tgt_cpu[g].astype(np.float64)
        cur_cpu = sub_vals[:, 0]
        # Совпадает с train_m100_cpu/train_m100_hybrid_v2: пара валидна строго на [0..T-2]
        t_valid = np.zeros(len(g), dtype=np.bool_)
        if len(g) >= 2:
            t_valid[:-1] = np.isfinite(sub_tgt[:-1] - cur_cpu[:-1])
        t_delta = np.where(t_valid, sub_tgt - cur_cpu, np.nan)
        sid = session_id if len(groups) == 1 else f"{session_id}__seg{k}"
        segs.append(
            TelemetrySegment(
                session_id=sid,
                device_id=device_id,
                source=source,
                timestamps_str=tuple(ts_str[i] for i in g),
                timestamps_ms=ts_ms[g].astype(np.int64),
                stages=tuple(stages[i] for i in g),
                values_raw=sub_vals,
                obs_mask=sub_obs,
                target_next_cpu=sub_tgt,
                target_delta_cpu=t_delta.astype(np.float64),
                target_valid_cpu=t_valid,
                gpu_temp_c=gpu_temp[g].astype(np.float64),
                target_gpu_temp_c=tgt_gpu[g].astype(np.float64),
                t_base_c=float(t_base_c),
            )
        )
    return segs


def load_m100_segments(parquet_path: Path) -> list[TelemetrySegment]:
    """Читает Parquet M100, проверяет уникальность времени и режет по разрывам сетки."""
    table = pq.read_table(parquet_path)
    ts_raw = table["timestamp"].to_pylist()
    devs_raw = table["device_id"].to_pylist()
    if not len(devs_raw) or any(not d for d in devs_raw) or any(t is None for t in ts_raw):
        raise ValueError(f"{parquet_path}: missing devices or timestamps")
    ts_str = [str(s) for s in ts_raw]
    ts_ms = _parse_ts_ms(ts_str)
    devs = [str(d) for d in devs_raw]
    cols_set = set(table.column_names)
    srcs = [str(s) if s is not None else "m100" for s in table["source"].to_pylist()] if "source" in cols_set else ["m100"] * len(devs)
    stages = ["" if s is None else str(s) for s in table["stage"].to_pylist()] if "stage" in cols_set else [""] * len(devs)

    vals = np.column_stack([_to_float_col(table[c]) for c in RAW_SIGNAL_COLS])
    tgt_cpu = _to_float_col(table[TARGET_COL])
    gpu_temp = _to_float_col(table["gpu_temp_c"]) if "gpu_temp_c" in cols_set else np.full(len(devs), np.nan)
    tgt_gpu = _to_float_col(table["target_gpu_temp_c"]) if "target_gpu_temp_c" in cols_set else np.full(len(devs), np.nan)

    by_dev: dict[str, list[int]] = {}
    for idx, d in enumerate(devs):
        by_dev.setdefault(d, []).append(idx)

    segs: list[TelemetrySegment] = []
    for dev in sorted(by_dev):
        ii = np.asarray(by_dev[dev], dtype=np.int64)
        segs.extend(
            _segments_from_arrays(
                session_id=dev,
                device_id=dev,
                source=srcs[ii[0]],
                ts_str=[ts_str[i] for i in ii],
                ts_ms=ts_ms[ii],
                stages=[stages[i] for i in ii],
                vals=vals[ii],
                tgt_cpu=tgt_cpu[ii],
                gpu_temp=gpu_temp[ii],
                tgt_gpu=tgt_gpu[ii],
            )
        )
    return segs


def fit_train_baselines(train_segs: list[TelemetrySegment]) -> dict[str, float]:
    """Считает T_base как медиану наблюдаемой cpu_temp_c по train для каждого устройства."""
    temps: dict[str, list[np.ndarray]] = {}
    for seg in train_segs:
        obs_t = seg.values_raw[seg.obs_mask[:, 0], 0]
        temps.setdefault(seg.device_id, []).append(obs_t)
    baselines: dict[str, float] = {}
    for dev, parts in sorted(temps.items()):
        arr = np.concatenate(parts)
        if not arr.size:
            raise ValueError(f"{dev}: нет наблюдаемых температур для расчёта T_base")
        baselines[dev] = float(np.median(arr))
    return baselines


def apply_baselines(segs: list[TelemetrySegment], baselines: dict[str, float]) -> list[TelemetrySegment]:
    """Привязывает зафиксированный T_base к каждому сегменту без пересчёта на оценке."""
    out: list[TelemetrySegment] = []
    for seg in segs:
        if seg.device_id not in baselines or not math.isfinite(baselines[seg.device_id]):
            raise ValueError(f"{seg.device_id}: отсутствует калибровка T_base")
        out.append(
            TelemetrySegment(
                session_id=seg.session_id,
                device_id=seg.device_id,
                source=seg.source,
                timestamps_str=seg.timestamps_str,
                timestamps_ms=seg.timestamps_ms,
                stages=seg.stages,
                values_raw=seg.values_raw,
                obs_mask=seg.obs_mask,
                target_next_cpu=seg.target_next_cpu,
                target_delta_cpu=seg.target_delta_cpu,
                target_valid_cpu=seg.target_valid_cpu,
                gpu_temp_c=seg.gpu_temp_c,
                target_gpu_temp_c=seg.target_gpu_temp_c,
                t_base_c=float(baselines[seg.device_id]),
            )
        )
    return out


def calibrate_prefix_segments(
    segs: list[TelemetrySegment],
    *,
    split_name: str,
    window_minutes: int = CALIBRATION_WINDOW_MINUTES,
    min_obs: int = MIN_CALIBRATION_OBS,
    rule_version: str = CALIBRATION_RULE_VERSION,
) -> tuple[list[TelemetrySegment], list[dict[str, Any]]]:
    """Калибрует новые узлы по начальному интервалу [start, start + window) и исключает его из оценки."""
    by_dev: dict[str, list[TelemetrySegment]] = {}
    for seg in segs:
        by_dev.setdefault(seg.device_id, []).append(seg)

    eval_segs: list[TelemetrySegment] = []
    manifest: list[dict[str, Any]] = []
    win_ms = int(window_minutes) * MINUTE_MS

    for dev in sorted(by_dev):
        dev_segs = sorted(by_dev[dev], key=lambda s: int(s.timestamps_ms[0]))
        start_ms = int(dev_segs[0].timestamps_ms[0])
        cutoff_ms = start_ms + win_ms
        cal_temps: list[np.ndarray] = []
        for s in dev_segs:
            mask_cal = (s.timestamps_ms < cutoff_ms) & s.obs_mask[:, 0]
            if np.any(mask_cal):
                cal_temps.append(s.values_raw[mask_cal, 0])
        obs_all = np.concatenate(cal_temps) if cal_temps else np.empty(0, dtype=np.float64)
        n_obs = int(obs_all.size)
        if n_obs < min_obs:
            manifest.append(
                {
                    "device_id": dev,
                    "split": split_name,
                    "source_session": f"{dev_segs[0].session_id}:prefix_{window_minutes}m",
                    "eval_session": dev_segs[0].session_id,
                    "start_utc": _fmt_ts_utc(start_ms),
                    "cutoff_utc": _fmt_ts_utc(cutoff_ms),
                    "n_observations": n_obs,
                    "t_base_c": None,
                    "rule_version": rule_version,
                    "status": "insufficient_calibration",
                }
            )
            continue

        t_base = float(np.median(obs_all))
        manifest.append(
            {
                "device_id": dev,
                "split": split_name,
                "source_session": f"{dev_segs[0].session_id}:prefix_{window_minutes}m",
                "eval_session": dev_segs[0].session_id,
                "start_utc": _fmt_ts_utc(start_ms),
                "cutoff_utc": _fmt_ts_utc(cutoff_ms),
                "n_observations": n_obs,
                "t_base_c": round(t_base, 6),
                "rule_version": rule_version,
                "status": "ok",
            }
        )
        for s in dev_segs:
            keep = s.timestamps_ms >= cutoff_ms
            if not np.any(keep):
                continue
            idx = np.flatnonzero(keep)
            eval_segs.extend(
                _segments_from_arrays(
                    session_id=s.session_id,
                    device_id=s.device_id,
                    source=s.source,
                    ts_str=[s.timestamps_str[i] for i in idx],
                    ts_ms=s.timestamps_ms[idx],
                    stages=[s.stages[i] for i in idx],
                    vals=s.values_raw[idx],
                    tgt_cpu=s.target_next_cpu[idx],
                    gpu_temp=s.gpu_temp_c[idx],
                    tgt_gpu=s.target_gpu_temp_c[idx],
                    t_base_c=t_base,
                )
            )
    return eval_segs, manifest


def convert_pc_csv_text_to_minute_rows(
    csv_text: str,
    *,
    min_samples_per_min: int = uf.MIN_SAMPLES_PER_MIN,
    fill_limit_min: int = uf.FILL_LIMIT_MIN,
) -> list[dict[str, Any]]:
    """Приводит 1-секундную или 1-минутную CSV-запись единого формата v1.0 к 1-минутной сетке."""
    reader = csv.DictReader(io.StringIO(csv_text))
    header = reader.fieldnames or []
    rows = list(reader)
    if len(rows) < 2:
        return []

    norm_rows = [
        {
            **{f: r.get(f, "") for f in uf.FIELDS},
            "source": r.get("source") or "pc",
            "stage": r.get("stage") or "",
        }
        for r in rows
    ]
    step_s = uf.detect_step(norm_rows)

    if step_s == 60:
        out: list[dict[str, Any]] = []
        for raw_row, norm_row in zip(rows, norm_rows):
            m: dict[str, Any] = {
                "timestamp": norm_row["timestamp"],
                "device_id": norm_row["device_id"],
                "source": norm_row["source"],
                "stage": norm_row["stage"],
            }
            for f in uf.FEATURES + [TARGET_COL, "target_gpu_temp_c"]:
                v = uf.num(raw_row.get(f, ""))
                m[f] = np.nan if v is None else float(v)
            out.append(m)
        if TARGET_COL not in header:
            for i, m in enumerate(out):
                nxt = out[i + 1] if i + 1 < len(out) else None
                same_next = (
                    nxt is not None
                    and nxt["device_id"] == m["device_id"]
                    and (uf.parse_ts(nxt["timestamp"]) - uf.parse_ts(m["timestamp"])).total_seconds() == 60
                )
                m[TARGET_COL] = nxt["cpu_temp_c"] if same_next else np.nan
                m["target_gpu_temp_c"] = nxt["gpu_temp_c"] if same_next else np.nan
        return out

    grid_str = uf.to_minute(
        norm_rows,
        targets=True,
        min_count=min_samples_per_min,
        fill_limit=fill_limit_min,
    )
    out_rows: list[dict[str, Any]] = []
    for row_str in grid_str:
        m = {
            "timestamp": row_str["timestamp"],
            "device_id": row_str["device_id"],
            "source": row_str["source"],
            "stage": row_str["stage"],
        }
        for f in uf.FEATURES + [TARGET_COL, "target_gpu_temp_c"]:
            v = uf.num(row_str.get(f, ""))
            m[f] = np.nan if v is None else float(v)
        out_rows.append(m)
    return out_rows


def _read_pc_source_items(sources: list[str]) -> list[tuple[str, str, str]]:
    """Возвращает [(stem, source_label, csv_text), ...] из CSV, папок или .zip."""
    raw_items: list[tuple[str, str, str]] = []
    for item in sources:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Не найден источник записей ПК: {p}")
        if p.is_dir():
            for cp in sorted(p.rglob("*.csv")):
                if cp.name.endswith("_1min.csv"):
                    continue
                raw_items.append((cp.stem, str(cp), cp.read_text(encoding="utf-8")))
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith(".csv") and not n.endswith("_1min.csv"):
                        raw_items.append((Path(n).stem, f"{p.name}:{n}", z.read(n).decode("utf-8")))
        elif p.suffix.lower() == ".csv":
            raw_items.append((p.stem, str(p), p.read_text(encoding="utf-8")))
        else:
            raise ValueError(f"Неподдерживаемый источник ПК: {p}")
    return raw_items


def _parse_pc_minute_session(stem: str, source_label: str, csv_text: str, role: str) -> PCMinuteSession | None:
    """Агрегирует 1-секундный или 1-минутный CSV в структуру PCMinuteSession."""
    # Для калибровки запрещаем ffill, чтобы в T_base входили только реально наблюдавшиеся минуты.
    rows_exp = convert_pc_csv_text_to_minute_rows(
        csv_text,
        fill_limit_min=0 if role == "calibration" else uf.FILL_LIMIT_MIN,
    )
    if len(rows_exp) < 2:
        return None
    rows_raw = (
        rows_exp
        if role == "calibration"
        else convert_pc_csv_text_to_minute_rows(csv_text, fill_limit_min=0)
    )
    ts_str = [r["timestamp"] for r in rows_exp]
    ts_ms = _parse_ts_ms(ts_str)
    dev_ids = {r["device_id"] for r in rows_exp}
    if len(dev_ids) != 1:
        raise ValueError(f"{source_label}: ожидался ровно один device_id в сессии, получено {sorted(dev_ids)}")
    dev_id = next(iter(dev_ids))
    src = rows_exp[0]["source"]
    stages = [r["stage"] for r in rows_exp]
    vals = np.array([[float(r[f]) for f in RAW_SIGNAL_COLS] for r in rows_exp], dtype=np.float64)
    tgt_cpu = np.array([float(r[TARGET_COL]) for r in rows_exp], dtype=np.float64)
    gpu_temp = np.array([float(r["gpu_temp_c"]) for r in rows_exp], dtype=np.float64)
    tgt_gpu = np.array([float(r["target_gpu_temp_c"]) for r in rows_exp], dtype=np.float64)
    obs_cpu_raw = np.array([math.isfinite(float(r["cpu_temp_c"])) for r in rows_raw], dtype=np.bool_)

    formatted_rows: list[dict[str, str]] = []
    for r in rows_exp:
        row_fmt = {
            "timestamp": r["timestamp"],
            "device_id": r["device_id"],
            "source": r["source"],
            "stage": r["stage"],
        }
        for k in uf.FEATURES + [TARGET_COL, "target_gpu_temp_c"]:
            val = r.get(k, np.nan)
            row_fmt[k] = uf.fmt(k, None if (val is None or (isinstance(val, float) and math.isnan(val))) else float(val))
        formatted_rows.append(row_fmt)

    return PCMinuteSession(
        session_id=stem,
        device_id=dev_id,
        source=src,
        role=role,
        source_label=source_label,
        timestamps_str=tuple(ts_str),
        timestamps_ms=ts_ms,
        stages=tuple(stages),
        values_raw=vals,
        target_next_cpu=tgt_cpu,
        gpu_temp_c=gpu_temp,
        target_gpu_temp_c=tgt_gpu,
        obs_cpu_temp_raw=obs_cpu_raw,
        formatted_rows=formatted_rows,
    )


def discover_default_pc_sources() -> list[str]:
    """Ищет записи ПК в каталогах монорепозитория (`data/demo`, `packages/realtime_features/examples`)."""
    candidates = [
        *sorted((ROOT / "data" / "demo").glob("*.csv")),
        *sorted((ROOT / "packages" / "realtime_features" / "examples").glob("*.csv")),
    ]
    return [str(p) for p in candidates if p.is_file() and not p.name.endswith("_1min.csv")]


def load_pc_segments(
    pc_sources: list[str],
    *,
    pc_calibrations: list[str] | None = None,
    pc_out_dir: Path | None = None,
    window_minutes: int = CALIBRATION_WINDOW_MINUTES,
    min_obs: int = MIN_CALIBRATION_OBS,
    rule_version: str = CALIBRATION_RULE_VERSION,
) -> tuple[list[TelemetrySegment], list[dict[str, Any]], list[dict[str, Any]]]:
    """Загружает сессии ПК, калибрует T_base до оценки и проверяет отсутствие дубликатов."""
    cal_sessions: list[PCMinuteSession] = []
    exp_sessions: list[PCMinuteSession] = []
    seen_cal: set[str] = set()
    seen_exp: set[str] = set()

    def _is_cal_path(label: str) -> bool:
        parts = [part.lower() for part in Path(label.replace(":", "/")).parts]
        return "calibration" in parts or Path(label).stem.endswith("_104939") or Path(label).stem.endswith("_144238")

    if pc_calibrations:
        for stem, label, text in _read_pc_source_items(pc_calibrations):
            if stem in seen_cal:
                continue
            seen_cal.add(stem)
            sess = _parse_pc_minute_session(stem, label, text, role="calibration")
            if sess is not None:
                cal_sessions.append(sess)

    for stem, label, text in _read_pc_source_items(pc_sources):
        if _is_cal_path(label):
            if stem in seen_cal:
                continue
            seen_cal.add(stem)
            sess = _parse_pc_minute_session(stem, label, text, role="calibration")
            if sess is not None:
                cal_sessions.append(sess)
            continue
        if stem in seen_exp:
            continue
        seen_exp.add(stem)
        sess = _parse_pc_minute_session(stem, label, text, role="experiment")
        if sess is not None:
            exp_sessions.append(sess)

    if pc_out_dir is not None:
        pc_out_dir.mkdir(parents=True, exist_ok=True)
        for s in [*cal_sessions, *exp_sessions]:
            uf.write_csv(pc_out_dir / f"{s.session_id}_1min.csv", s.formatted_rows, targets=True)

    cal_by_dev: dict[str, list[PCMinuteSession]] = {}
    for c in cal_sessions:
        cal_by_dev.setdefault(c.device_id, []).append(c)
    for dev in cal_by_dev:
        cal_by_dev[dev].sort(key=lambda s: int(s.timestamps_ms[0]))

    exp_sessions.sort(key=lambda s: (s.device_id, int(s.timestamps_ms[0])))
    seen_dev_ts: set[tuple[str, int]] = set()

    segments: list[TelemetrySegment] = []
    session_manifest: list[dict[str, Any]] = []
    cal_manifest: list[dict[str, Any]] = []
    win_ms = int(window_minutes) * MINUTE_MS

    for s in exp_sessions:
        preceding = [c for c in cal_by_dev.get(s.device_id, []) if int(c.timestamps_ms[-1]) <= int(s.timestamps_ms[0])]
        if preceding:
            cal = preceding[-1]
            c_start = int(cal.timestamps_ms[0])
            c_end = int(cal.timestamps_ms[-1])
            c_cutoff = min(c_start + win_ms, c_end + MINUTE_MS)
            cal_mask = (cal.timestamps_ms < c_cutoff) & cal.obs_cpu_temp_raw
            obs_temps = cal.values_raw[cal_mask, 0]
            n_obs = int(obs_temps.size)
            cal_session_id = cal.session_id
            eval_start_idx = 0
            cutoff_utc = _fmt_ts_utc(int(s.timestamps_ms[0]))
            cal_start_utc = _fmt_ts_utc(c_start)
        else:
            # Фолбэк без отдельной калибровки: префикс [start, start + window) самой записи.
            s_start = int(s.timestamps_ms[0])
            c_cutoff = s_start + win_ms
            cal_mask = (s.timestamps_ms < c_cutoff) & s.obs_cpu_temp_raw
            obs_temps = s.values_raw[cal_mask, 0]
            n_obs = int(obs_temps.size)
            cal_session_id = f"{s.session_id}:prefix_{window_minutes}m"
            eval_indices = np.flatnonzero(s.timestamps_ms >= c_cutoff)
            eval_start_idx = int(eval_indices[0]) if eval_indices.size else len(s.timestamps_ms)
            cutoff_utc = _fmt_ts_utc(c_cutoff)
            cal_start_utc = _fmt_ts_utc(s_start)

        if n_obs < min_obs or eval_start_idx >= len(s.timestamps_ms):
            status = "insufficient_calibration" if n_obs < min_obs else "no_post_calibration_rows"
            cal_manifest.append(
                {
                    "device_id": s.device_id,
                    "split": "pc",
                    "source_session": cal_session_id,
                    "eval_session": s.session_id,
                    "start_utc": cal_start_utc,
                    "cutoff_utc": cutoff_utc,
                    "n_observations": n_obs,
                    "t_base_c": None,
                    "rule_version": rule_version,
                    "status": status,
                }
            )
            session_manifest.append(
                {
                    "session_id": s.session_id,
                    "device_id": s.device_id,
                    "calibration_session": cal_session_id,
                    "calibration_obs": n_obs,
                    "t_base_c": None,
                    "minutes": 0,
                    "cpu_pairs": 0,
                    "gpu_pairs": 0,
                    "start_utc": s.timestamps_str[0],
                    "end_utc": s.timestamps_str[-1],
                    "status": status,
                }
            )
            continue

        t_base = float(np.median(obs_temps))
        sl = slice(eval_start_idx, len(s.timestamps_ms))
        eval_ts_ms = s.timestamps_ms[sl]
        for ms in eval_ts_ms.tolist():
            key = (s.device_id, int(ms))
            if key in seen_dev_ts:
                raise ValueError(f"{s.device_id}: duplicate timestamp {_fmt_ts_utc(ms)} across PC sessions ({s.session_id})")
            seen_dev_ts.add(key)

        segs_s = _segments_from_arrays(
            session_id=s.session_id,
            device_id=s.device_id,
            source=s.source,
            ts_str=list(s.timestamps_str[sl]),
            ts_ms=eval_ts_ms,
            stages=list(s.stages[sl]),
            vals=s.values_raw[sl],
            tgt_cpu=s.target_next_cpu[sl],
            gpu_temp=s.gpu_temp_c[sl],
            tgt_gpu=s.target_gpu_temp_c[sl],
            t_base_c=t_base,
        )
        segments.extend(segs_s)
        cpu_pairs = sum(int(seg.target_valid_cpu.sum()) for seg in segs_s)
        gpu_pairs = sum(
            int((np.isfinite(seg.gpu_temp_c[:-1]) & np.isfinite(seg.target_gpu_temp_c[:-1])).sum())
            for seg in segs_s
            if len(seg.gpu_temp_c) >= 2
        )
        cal_manifest.append(
            {
                "device_id": s.device_id,
                "split": "pc",
                "source_session": cal_session_id,
                "eval_session": s.session_id,
                "start_utc": cal_start_utc,
                "cutoff_utc": cutoff_utc,
                "n_observations": n_obs,
                "t_base_c": round(t_base, 6),
                "rule_version": rule_version,
                "status": "ok",
            }
        )
        session_manifest.append(
            {
                "session_id": s.session_id,
                "device_id": s.device_id,
                "calibration_session": cal_session_id,
                "calibration_obs": n_obs,
                "t_base_c": round(t_base, 6),
                "minutes": int(len(eval_ts_ms)),
                "cpu_pairs": cpu_pairs,
                "gpu_pairs": gpu_pairs,
                "start_utc": s.timestamps_str[sl][0],
                "end_utc": s.timestamps_str[sl][-1],
                "status": "ok",
            }
        )

    return segments, session_manifest, cal_manifest


def segment_relative_values(seg: TelemetrySegment) -> np.ndarray:
    """Возвращает 3 согласованных признака: [cpu_temp_c - T_base, cpu_util_pct, mem_used_pct]."""
    if not math.isfinite(seg.t_base_c):
        raise ValueError(f"{seg.device_id}: сегмент не откалиброван по T_base")
    out = seg.values_raw.copy()
    out[:, 0] = out[:, 0] - seg.t_base_c
    return out


def build_causal_segment_features(seg: TelemetrySegment, v_fill: np.ndarray) -> dict[str, np.ndarray]:
    """Строит каузальные признаки длины 9 по [T - T_base, cpu_util, mem_used] без утечек."""
    rel = segment_relative_values(seg)
    t_len, n_feat = rel.shape
    obs = seg.obs_mask  # (T, 3)

    dx_raw = np.full((t_len, n_feat), np.nan, dtype=np.float64)
    if t_len > 1:
        valid_d = obs[1:] & obs[:-1]
        dx_raw[1:] = np.where(valid_d, rel[1:] - rel[:-1], np.nan)
    x_gbdt = np.hstack([rel, dx_raw, obs.astype(np.float64)])

    x_ffill = np.empty((t_len, n_feat), dtype=np.float64)
    cur = np.asarray(v_fill, dtype=np.float64).copy()
    for t in range(t_len):
        m = obs[t]
        row = cur.copy()
        row[m] = rel[t, m]
        x_ffill[t] = row
        cur = row

    dx_ffill = np.zeros((t_len, n_feat), dtype=np.float64)
    obs_delta = np.zeros((t_len, n_feat), dtype=np.float64)
    if t_len > 1:
        dx_ffill[1:] = x_ffill[1:] - x_ffill[:-1]
        obs_delta[1:] = (obs[1:] & obs[:-1]).astype(np.float64)

    return {
        "x_gbdt": x_gbdt,
        "x_ffill": x_ffill,
        "dx_ffill": dx_ffill,
        "obs": obs.astype(np.float64),
        "obs_delta": obs_delta,
    }


def make_scaled_linear_matrix(
    feats: dict[str, np.ndarray],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    dx_mean: np.ndarray,
    dx_std: np.ndarray,
) -> np.ndarray:
    """Нормализует [x, dx] с занулением пропусков и сохранением бинарной маски наблюдений."""
    xs = ((feats["x_ffill"] - x_mean) / x_std) * feats["obs"]
    dxs = ((feats["dx_ffill"] - dx_mean) / dx_std) * feats["obs_delta"]
    return np.hstack([xs, dxs, feats["obs"]])


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Считает CPU MAE, RMSE, отношения к persistence и среднюю знаковую ошибку (pred - true)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    mae0 = float(np.abs(yt).mean())
    rmse0 = float(np.sqrt(np.mean(yt**2)))
    bias0 = float(np.mean(-yt))
    return {
        "pairs": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "mae0": mae0,
        "rmse0": rmse0,
        "bias0": bias0,
        "mae_ratio": mae / mae0 if mae0 > 0 else float("nan"),
        "rmse_ratio": rmse / rmse0 if rmse0 > 0 else float("nan"),
        "mae_skill_pct": (1.0 - mae / mae0) * 100.0 if mae0 > 0 else float("nan"),
        "rmse_skill_pct": (1.0 - rmse / rmse0) * 100.0 if rmse0 > 0 else float("nan"),
    }


def _masked_reg_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss_type: str) -> torch.Tensor:
    diff = pred - target
    elem = diff * diff if loss_type == "mse" else torch.abs(diff)
    mt = mask.to(torch.float32)
    return (elem * mt).sum() / mt.sum().clamp(min=1.0)


def _segment_scaled_tensor(seg: TelemetrySegment, preproc: dict[str, np.ndarray]) -> torch.Tensor:
    f = build_causal_segment_features(seg, preproc["v_fill"])
    arr = make_scaled_linear_matrix(
        f, preproc["x_mean"], preproc["x_std"], preproc["dx_mean"], preproc["dx_std"]
    ).astype(np.float32)
    return torch.from_numpy(arr)


def _val_loss_score(val_segs: list[TelemetrySegment], preds: list[np.ndarray], loss_type: str) -> float:
    metrics = _evaluate_validation_only(val_segs, preds)
    return float(metrics["rmse" if loss_type == "mse" else "mae"])


class RecurrentClassicForecaster(nn.Module):
    """Потоковая рекуррентная сеть (GRU или LSTM) на 9 CPU-признаках -> 1 цель (ΔT_cpu)."""

    def __init__(
        self,
        arch: str = "gru",
        in_dim: int = 9,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if arch not in ("gru", "lstm"):
            raise ValueError(f"Ожидалось arch='gru'|'lstm', получено {arch!r}")
        self.arch = arch
        rnn_cls = nn.GRU if arch == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            in_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.drop(self.norm(out))).squeeze(-1)


def train_recurrent_classic(
    train_segs: list[TelemetrySegment],
    val_segs: list[TelemetrySegment],
    preproc: dict[str, np.ndarray],
    device: torch.device,
    *,
    arch: str = "gru",
    loss_type: str = "mse",
    hidden: int = 64,
    layers: int = 2,
    window: int = 128,
    warmup: int = 16,
    batch_size: int = 128,
    max_epochs: int = 25,
    patience: int = 6,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[RecurrentClassicForecaster, float, dict[str, Any]]:
    """Обучает потоковую GRU/LSTM на train с ранней остановкой по validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_scale = float(preproc["y_scale"][0])
    tr_xs = [_segment_scaled_tensor(s, preproc) for s in train_segs]
    tr_ys = [torch.from_numpy(np.nan_to_num(s.target_delta_cpu, nan=0.0).astype(np.float32) / y_scale) for s in train_segs]
    tr_ms = [torch.from_numpy(s.target_valid_cpu) for s in train_segs]
    val_xs = [_segment_scaled_tensor(s, preproc) for s in val_segs]

    eligible = [i for i, x in enumerate(tr_xs) if len(x) >= window]
    seg_weights = np.array([len(tr_xs[i]) - window + 1 for i in eligible], dtype=np.float64)
    seg_weights /= seg_weights.sum()

    model = RecurrentClassicForecaster(arch=arch, in_dim=9, hidden=hidden, layers=layers, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    steps_per_epoch = 250
    tag = f"{arch}_{loss_type}"

    for ep in range(1, max_epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_epoch):
            chosen = rng.choice(eligible, size=batch_size, p=seg_weights)
            xb_list, yb_list, mb_list = [], [], []
            for idx_s in chosen:
                n_s = len(tr_xs[idx_s])
                st = int(rng.integers(0, n_s - window + 1))
                xb_list.append(tr_xs[idx_s][st : st + window])
                yb_list.append(tr_ys[idx_s][st : st + window])
                mb_list.append(tr_ms[idx_s][st : st + window])
            xb = torch.stack(xb_list, dim=0).to(device)
            yb = torch.stack(yb_list, dim=0).to(device)
            mb = torch.stack(mb_list, dim=0).to(device)

            opt.zero_grad()
            pred = model(xb)[:, warmup:]
            loss = _masked_reg_loss(pred, yb[:, warmup:], mb[:, warmup:], loss_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())

        sched.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for vx in val_xs:
                vp = model(vx.unsqueeze(0).to(device))[0].cpu().numpy().astype(np.float64) * y_scale
                val_preds.append(vp)
        val_score = _val_loss_score(val_segs, val_preds, loss_type=loss_type)
        improved = val_score < best_score
        if improved:
            best_score = val_score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
        elif ep - best_epoch >= patience:
            print(f"[{tag}] early stop on ep {ep} (best_ep={best_epoch}, val={best_score:.4f})")
            break
        if ep in (1, 5, 10, 15, 20, max_epochs) or improved:
            print(f"[{tag}] ep {ep:2d}: train_loss={tot_loss/steps_per_epoch:.4f} val_score={val_score:.4f} {'*' if improved else ''}")

    model.load_state_dict(best_state)
    model.eval()
    model.cpu()
    return model, y_scale, {"arch": arch, "best_epoch": best_epoch, "loss_type": loss_type, "hidden": hidden, "layers": layers}


def predict_recurrent_segments(
    model: RecurrentClassicForecaster,
    segs: list[TelemetrySegment],
    preproc: dict[str, np.ndarray],
) -> list[np.ndarray]:
    model.eval()
    ys = float(preproc["y_scale"][0])
    out: list[np.ndarray] = []
    with torch.no_grad():
        for seg in segs:
            x = _segment_scaled_tensor(seg, preproc)
            pr = model(x.unsqueeze(0))[0].cpu().numpy().astype(np.float64) * ys
            out.append(pr)
    return out


class TransformerClassicForecaster(nn.Module):
    """Каузальный оконный Temporal Transformer по (B, W, 9) -> (B,)."""

    def __init__(
        self,
        in_dim: int = 9,
        d_model: int = 64,
        nhead: int = 4,
        layers: int = 2,
        window: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.window = int(window)
        self.nhead = int(nhead)
        self.d_model = int(d_model)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.window, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model * 2, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def _causal_padding_mask(self, pad_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        bsz, w_len = pad_mask.shape
        device = pad_mask.device
        upper = torch.triu(torch.ones((w_len, w_len), dtype=torch.bool, device=device), diagonal=1)
        diag = torch.eye(w_len, dtype=torch.bool, device=device)
        bad = (upper.unsqueeze(0) | pad_mask.unsqueeze(1)) & (~diag.unsqueeze(0))
        attn_mask = torch.zeros((bsz, w_len, w_len), dtype=dtype, device=device)
        attn_mask.masked_fill_(bad, float("-inf"))
        return attn_mask.unsqueeze(1).expand(bsz, self.nhead, w_len, w_len).reshape(bsz * self.nhead, w_len, w_len)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, w_len, _ = x.shape
        if pad_mask is None:
            pad_mask = torch.zeros((bsz, w_len), dtype=torch.bool, device=x.device)
        tok = self.in_proj(x) + self.pos_emb[:, -w_len:, :]
        attn_mask = self._causal_padding_mask(pad_mask, tok.dtype)
        seq_out = self.encoder(tok, mask=attn_mask)
        h_last = self.out_norm(seq_out[:, -1, :] + tok[:, -1, :])
        valid_f = (~pad_mask).to(seq_out.dtype).unsqueeze(-1)
        h_mean = (seq_out * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        return self.head(self.drop(torch.cat([h_last, h_mean], dim=-1))).squeeze(-1)


def _build_segment_windows(x_seg: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    t_len, n_ch = x_seg.shape
    pad = torch.zeros((window - 1, n_ch), dtype=x_seg.dtype)
    x_pad = torch.cat([pad, x_seg], dim=0)
    win_x = x_pad.unfold(0, window, 1).permute(0, 2, 1)  # (T, W, C)

    valid_pad = torch.cat(
        [
            torch.zeros(window - 1, dtype=torch.bool),
            torch.ones(t_len, dtype=torch.bool),
        ]
    )
    pad_mask = ~valid_pad.unfold(0, window, 1)
    return win_x, pad_mask


def predict_transformer_segments(
    model: TransformerClassicForecaster,
    segs: list[TelemetrySegment],
    preproc: dict[str, np.ndarray],
    device: torch.device | None = None,
    batch_size: int = 2048,
) -> list[np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device if device is None else device
    ys = float(preproc["y_scale"][0])
    out: list[np.ndarray] = []
    with torch.no_grad():
        for seg in segs:
            x_seg = _segment_scaled_tensor(seg, preproc)
            win_x, pad_mask = _build_segment_windows(x_seg, model.window)
            preds = []
            for st in range(0, len(seg.timestamps_ms), batch_size):
                en = min(st + batch_size, len(seg.timestamps_ms))
                preds.append(model(win_x[st:en].to(dev), pad_mask[st:en].to(dev)).cpu().numpy().astype(np.float64) * ys)
            out.append(np.concatenate(preds))
    return out


def train_transformer_classic(
    train_segs: list[TelemetrySegment],
    val_segs: list[TelemetrySegment],
    preproc: dict[str, np.ndarray],
    device: torch.device,
    *,
    loss_type: str = "mse",
    d_model: int = 64,
    nhead: int = 4,
    layers: int = 2,
    window: int = 32,
    batch_size: int = 512,
    max_epochs: int = 20,
    patience: int = 5,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[TransformerClassicForecaster, float, dict[str, Any]]:
    """Обучает каузальный Temporal Transformer на train с ранней остановкой по validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_scale = float(preproc["y_scale"][0])
    tr_wins: list[tuple[torch.Tensor, torch.Tensor]] = []
    tr_ys: list[torch.Tensor] = []
    tr_ms: list[torch.Tensor] = []
    tr_idx_pairs: list[tuple[int, int]] = []
    for seg_i, seg in enumerate(train_segs):
        x_seg = _segment_scaled_tensor(seg, preproc)
        tr_wins.append(_build_segment_windows(x_seg, window))
        tr_ys.append(torch.from_numpy(np.nan_to_num(seg.target_delta_cpu, nan=0.0).astype(np.float32) / y_scale))
        tr_ms.append(torch.from_numpy(seg.target_valid_cpu))
        for ti in np.flatnonzero(seg.target_valid_cpu):
            tr_idx_pairs.append((seg_i, int(ti)))

    tr_pairs_arr = np.asarray(tr_idx_pairs, dtype=np.int32)
    val_wins = [_build_segment_windows(_segment_scaled_tensor(s, preproc), window) for s in val_segs]

    model = TransformerClassicForecaster(
        in_dim=9, d_model=d_model, nhead=nhead, layers=layers, window=window, dropout=0.15
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    steps_per_epoch = 250
    tag = f"transformer_{loss_type}"

    for ep in range(1, max_epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_epoch):
            picks = rng.integers(0, len(tr_pairs_arr), size=batch_size)
            batch_pairs = tr_pairs_arr[picks]
            xb_l, pm_l, yb_l, mb_l = [], [], [], []
            for seg_i, ti in batch_pairs:
                wx, wpm = tr_wins[int(seg_i)]
                xb_l.append(wx[int(ti)])
                pm_l.append(wpm[int(ti)])
                yb_l.append(tr_ys[int(seg_i)][int(ti)])
                mb_l.append(tr_ms[int(seg_i)][int(ti)])
            xb = torch.stack(xb_l, dim=0).to(device)
            pm = torch.stack(pm_l, dim=0).to(device)
            yb = torch.stack(yb_l, dim=0).to(device)
            mb = torch.stack(mb_l, dim=0).to(device)

            opt.zero_grad()
            pred = model(xb, pm)
            loss = _masked_reg_loss(pred, yb, mb, loss_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())

        sched.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for wx, wpm in val_wins:
                parts = []
                for st in range(0, len(wx), 2048):
                    en = min(st + 2048, len(wx))
                    parts.append(model(wx[st:en].to(device), wpm[st:en].to(device)).cpu().numpy().astype(np.float64) * y_scale)
                val_preds.append(np.concatenate(parts))
        val_score = _val_loss_score(val_segs, val_preds, loss_type=loss_type)
        improved = val_score < best_score
        if improved:
            best_score = val_score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
        elif ep - best_epoch >= patience:
            print(f"[{tag}] early stop on ep {ep} (best_ep={best_epoch}, val={best_score:.4f})")
            break
        if ep in (1, 5, 10, 15, max_epochs) or improved:
            print(f"[{tag}] ep {ep:2d}: train_loss={tot_loss/steps_per_epoch:.4f} val_score={val_score:.4f} {'*' if improved else ''}")

    model.load_state_dict(best_state)
    model.eval()
    model.cpu()
    return model, y_scale, {
        "arch": "transformer",
        "best_epoch": best_epoch,
        "loss_type": loss_type,
        "d_model": d_model,
        "nhead": nhead,
        "layers": layers,
        "window": window,
    }


def _check_snn_run_alignment(run_meta: dict[str, Any], train_baselines: dict[str, float], run_dir: Path) -> None:
    if tuple(run_meta.get("input_features", ())) != CPU_PROTOCOL_FEATURES:
        raise ValueError(f"{run_dir}: несовместимый список признаков {run_meta.get('input_features')}")
    if run_meta.get("target") != TARGET_NAME or run_meta.get("horizon_minutes") != 1:
        raise ValueError(f"{run_dir}: несовместимая цель/горизонт {run_meta.get('target')}/{run_meta.get('horizon_minutes')}")
    snn_bases = {k: float(v) for k, v in run_meta["cpu_t_base_c"].items()}
    if set(snn_bases) != set(train_baselines):
        raise ValueError(f"{run_dir}: набор устройств T_base не совпадает с train")
    for dev, val in train_baselines.items():
        if abs(snn_bases[dev] - val) > 1e-9:
            raise ValueError(f"{run_dir}: T_base для {dev} расходится ({snn_bases[dev]} vs {val})")


def predict_snn_cpu_altai_segments(run_dir: Path, segs: list[TelemetrySegment]) -> list[np.ndarray]:
    """Инференс экспортированной спайковой модели m100_cpu_altai по сегментам."""
    import altai_hardware as ah
    from telemetry_encoder import TelemetryEncoder

    encoder = TelemetryEncoder.from_dict(json.loads((run_dir / "encoder.json").read_text(encoding="utf-8")))
    spec = ah.load_altai_spec(run_dir / "altai_spec.npz")
    with np.load(run_dir / "decoder_weights.npz", allow_pickle=False) as f:
        dec_weights = f["dec_weights"].astype(np.float64)

    out: list[np.ndarray] = []
    for seg in segs:
        rel = segment_relative_values(seg)
        encoder.reset()
        spikes = np.zeros((len(rel), encoder.n_inputs), dtype=np.uint8)
        for t, row in enumerate(rel):
            spikes[t, encoder.encode(dict(zip(CPU_PROTOCOL_FEATURES, row)))] = 1
        sim_sp, stats = ah.simulate_altai_network(spec, spikes)
        if not stats["within_16bit_potential"]:
            raise RuntimeError(f"{run_dir}: потенциал AltAI вышел за диапазон int16 на {seg.session_id}")
        out.append((sim_sp @ dec_weights).astype(np.float64))
    encoder.reset()
    return out


def predict_snn_hybrid_v2_segments(
    run_dir: Path,
    segs: list[TelemetrySegment],
    *,
    onnx_python: Path | None = None,
) -> list[np.ndarray]:
    """Инференс экспортированной гибридной модели m100_cpu_hybrid_v2 (ONNX + AltAI + декодер)."""
    rel_arrays = [segment_relative_values(s) for s in segs]
    try:
        import onnxruntime  # noqa: F401
        return _run_hybrid_v2_in_process(run_dir, rel_arrays)
    except ImportError:
        py = onnx_python or (ROOT / ".venv-train" / "bin" / "python")
        if not py.exists():
            raise RuntimeError("Для инференса m100_cpu_hybrid_v2 требуется onnxruntime")
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.npz"
            out_p = Path(td) / "out.npz"
            np.savez_compressed(in_p, **{f"s{i:06d}": arr for i, arr in enumerate(rel_arrays)})
            env = dict(os.environ)
            src_dir = str(Path(__file__).resolve().parent)
            env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
            res = subprocess.run(
                [str(py), str(Path(__file__).resolve()), "--hybrid-infer-worker", str(run_dir), str(in_p), str(out_p)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Hybrid ONNX worker failed:\n{res.stderr}\n{res.stdout}")
            with np.load(out_p, allow_pickle=False) as f:
                return [f[k] for k in sorted(f.files)]


def save_unified_predictions_parquet(
    out_path: Path,
    segs: list[TelemetrySegment],
    pred_deltas_list: list[np.ndarray],
    model_name: str,
    model_version: str,
) -> dict[str, Any]:
    """Сохраняет прогнозы в 18-колоночном Parquet-формате (GPU-прогнозы = null в CPU-протоколе)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list[Any]] = {c: [] for c in PREDICTION_COLUMNS}

    for seg, p_del in zip(segs, pred_deltas_list):
        p_arr = np.asarray(p_del, dtype=np.float64).reshape(-1)
        cur_cpu = seg.values_raw[:, 0]
        obs_cpu = seg.obs_mask[:, 0]

        for t in range(len(seg.timestamps_ms)):
            cols["timestamp"].append(seg.timestamps_str[t])
            cols["target_timestamp"].append(_fmt_ts_utc(int(seg.timestamps_ms[t]) + MINUTE_MS))
            cols["device_id"].append(seg.device_id)
            cols["source"].append(seg.source)
            cols["stage"].append(seg.stages[t])
            cols["session_id"].append(seg.session_id)

            c_now = float(cur_cpu[t]) if obs_cpu[t] else None
            c_tgt = float(seg.target_next_cpu[t]) if np.isfinite(seg.target_next_cpu[t]) else None
            c_td = float(seg.target_delta_cpu[t]) if seg.target_valid_cpu[t] else None
            c_pd = float(p_arr[t]) if (obs_cpu[t] and np.isfinite(p_arr[t])) else None
            c_pn = (c_now + c_pd) if (c_now is not None and c_pd is not None) else None
            cols["cpu_temp_c"].append(c_now)
            cols["target_cpu_temp_c"].append(c_tgt)
            cols["pred_cpu_temp_c"].append(c_pn)
            cols["true_delta_cpu_temp_c"].append(c_td)
            cols["pred_delta_cpu_temp_c"].append(c_pd)

            g_now = float(seg.gpu_temp_c[t]) if np.isfinite(seg.gpu_temp_c[t]) else None
            g_tgt = float(seg.target_gpu_temp_c[t]) if np.isfinite(seg.target_gpu_temp_c[t]) else None
            g_td = (g_tgt - g_now) if (g_now is not None and g_tgt is not None and t + 1 < len(seg.timestamps_ms)) else None
            cols["gpu_temp_c"].append(g_now)
            cols["target_gpu_temp_c"].append(g_tgt)
            cols["pred_gpu_temp_c"].append(None)
            cols["true_delta_gpu_temp_c"].append(g_td)
            cols["pred_delta_gpu_temp_c"].append(None)

            cols["model"].append(model_name)
            cols["model_version"].append(model_version)

    schema = pa.schema(
        [
            ("timestamp", pa.large_string()),
            ("target_timestamp", pa.large_string()),
            ("device_id", pa.large_string()),
            ("source", pa.large_string()),
            ("stage", pa.large_string()),
            ("session_id", pa.large_string()),
            ("cpu_temp_c", pa.float64()),
            ("target_cpu_temp_c", pa.float64()),
            ("pred_cpu_temp_c", pa.float64()),
            ("true_delta_cpu_temp_c", pa.float64()),
            ("pred_delta_cpu_temp_c", pa.float64()),
            ("gpu_temp_c", pa.float64()),
            ("target_gpu_temp_c", pa.float64()),
            ("pred_gpu_temp_c", pa.float64()),
            ("true_delta_gpu_temp_c", pa.float64()),
            ("pred_delta_gpu_temp_c", pa.float64()),
            ("model", pa.large_string()),
            ("model_version", pa.large_string()),
        ]
    )
    table = pa.table(cols, schema=schema)
    pq.write_table(table, out_path, compression="zstd")
    return {
        "rows": table.num_rows,
        "cpu_valid_targets": sum(int(s.target_valid_cpu.sum()) for s in segs),
    }


def _evaluate_validation_only(val_segs: list[TelemetrySegment], pred_deltas: list[np.ndarray]) -> dict[str, Any]:
    y_t = np.concatenate([s.target_delta_cpu[s.target_valid_cpu] for s in val_segs])
    y_p = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1)[s.target_valid_cpu] for s, p in zip(val_segs, pred_deltas)])
    return eval_regression_metrics(y_t, y_p)


def assert_protocol_parity(
    preds_dir: Path,
    model_names: list[str],
    split: str = "val",
    *,
    compute_persistence: bool = True,
) -> dict[str, Any]:
    """Проверяет, что у всех моделей на одном сплите совпадают ключи пар и истинные цели."""
    ref_keys: list[tuple[str, str, str]] | None = None
    ref_true: np.ndarray | None = None

    for name in model_names:
        tbl = pq.read_table(
            preds_dir / name / f"{split}.parquet",
            columns=["device_id", "timestamp", "target_timestamp", "true_delta_cpu_temp_c", "pred_delta_cpu_temp_c"],
        )
        td = tbl["true_delta_cpu_temp_c"].to_numpy(zero_copy_only=False)
        pd = tbl["pred_delta_cpu_temp_c"].to_numpy(zero_copy_only=False)
        valid = np.isfinite(td)
        if not np.all(np.isfinite(pd[valid])):
            raise AssertionError(f"{name}/{split}: обнаружены нефинитные прогнозы на валидных парах")
        devs = tbl["device_id"].to_pylist()
        ts = tbl["timestamp"].to_pylist()
        tts = tbl["target_timestamp"].to_pylist()
        keys = [(devs[i], ts[i], tts[i]) for i in np.flatnonzero(valid)]
        true_v = td[valid].astype(np.float64)

        if ref_keys is None:
            ref_keys, ref_true = keys, true_v
        else:
            if keys != ref_keys:
                raise AssertionError(f"Нарушена согласованность ключей (device_id, timestamp, target_timestamp) у {name} на {split}")
            if not np.allclose(true_v, ref_true, atol=1e-12):
                raise AssertionError(f"Нарушена согласованность true_delta у {name} на {split}")

    assert ref_keys is not None and ref_true is not None
    info: dict[str, Any] = {"split": split, "pairs": len(ref_keys)}
    if compute_persistence:
        info["persistence"] = eval_regression_metrics(ref_true, np.zeros_like(ref_true))
    return info


def _git_head_short() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _write_bundle_docs(
    out_dir: Path,
    val_summary: dict[str, Any],
    pc_manifest: list[dict[str, Any]],
    cal_manifest: list[dict[str, Any]],
    versions: dict[str, Any],
) -> None:
    val_pairs = next(iter(val_summary.values()))["val"]["pairs"]
    val_pairs_str = f"{val_pairs:,}".replace(",", " ")
    lines = [
        "# Классические модели сравнения и модели SNN на выборке M100 (апрель 2022) — таблица на `validation`\n",
        "- **Единый CPU-протокол:** 3 входных сигнала (`cpu_temp_c − T_base`, `cpu_util_pct`, `mem_used_pct`), цель `ΔT_cpu` на минуту вперёд, одинаковые разбиения непрерывных сегментов и обработка пропусков.",
        "- **Обучение:** `train.parquet` (1–18 апреля 2022, 14 узлов M100); `T_base` — медиана наблюдаемой `cpu_temp_c` каждого узла на `train`.",
        f"- **Валидация (таблица ниже):** `val.parquet` (19–22 апреля 2022, 14 узлов, `{val_pairs_str}` валидных минутных пар; по всем моделям сверены ключи `(device_id, timestamp, target_timestamp)`, цели и `persistence`).",
        "- **Калибровка новых устройств (`cal-v1`):** `T_base` по предшествующему интервалу `30` мин (`>= 15` наблюдений), калибровочные строки исключены из оценки.",
        "- **Без подглядывания в `test`:** `test_time.parquet`, `test_nodes.parquet` и записи ПК использованы исключительно для forward-инференса и сохранения Parquet; их метрики не вычислялись и не использовались при выборе моделей и гиперпараметров.\n",
        "## Таблица метрик на `validation` (CPU, °C)\n",
        "| Модель | Семейство | Версия | Прогнозов | CPU MAE (°C) | CPU RMSE (°C) | MAE/MAE₀ | RMSE/RMSE₀ | Bias (°C/мин) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for name, info in val_summary.items():
        v = info["val"]
        lines.append(
            f"| `{name}` | {info['family']} | `{info['version']}` | {v['pairs']} | "
            f"{v['mae']:.4f} | {v['rmse']:.4f} | {v['mae_ratio']:.4f} | {v['rmse_ratio']:.4f} | {v['bias']:+.4f} |"
        )

    saved_model_files = sorted(p.name for p in (out_dir / "models").iterdir() if p.is_file())
    pc_devs = sorted({r["device_id"] for r in pc_manifest if r.get("status") == "ok"})
    pc_devs_str = ", ".join(f"`{d}`" for d in pc_devs) if pc_devs else "нет"
    lines.extend(
        [
            "",
            "## Состав пакета\n",
            f"- Зафиксированная версия / git commit: `{versions['model_version']}` (`git:{versions['git_commit']}`)",
            "- Скрипт обучения: [`packages/knp_forecast/src/train_m100_classics.py`](../../packages/knp_forecast/src/train_m100_classics.py)",
            f"- Сохранённые модели: `models/` ({', '.join(f'`{f}`' for f in saved_model_files)})",
            "- Файлы прогнозов: `predictions/<модель>/{val,test_time,test_nodes,pc}.parquet` (`PREDICTIONS_FORMAT.md`)",
            f"- Калибровка новых устройств (`cal-v1`): `calibration_manifest.csv`, `calibration_manifest.json` (записей: {len(cal_manifest)})",
            f"- Записи ПК ({pc_devs_str}, сессий оценки: {sum(1 for r in pc_manifest if r.get('status') == 'ok')}): `pc_inputs_1min/` и `pc_sessions.csv`",
        ]
    )
    (out_dir / "validation_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    csv_rows = []
    for name, info in val_summary.items():
        v = info["val"]
        csv_rows.append(
            {
                "model": name,
                "family": info["family"],
                "version": info["version"],
                "pairs": v["pairs"],
                "cpu_mae_c": round(v["mae"], 6),
                "cpu_rmse_c": round(v["rmse"], 6),
                "cpu_mae_ratio": round(v["mae_ratio"], 6),
                "cpu_rmse_ratio": round(v["rmse_ratio"], 6),
                "cpu_bias_c_per_min": round(v["bias"], 6),
                "mae_skill_pct": round(v["mae_skill_pct"], 6),
                "rmse_skill_pct": round(v["rmse_skill_pct"], 6),
            }
        )
    with open(out_dir / "validation_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(csv_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/m100_apr2022"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pc-sources", nargs="*", default=None, help="CSV / папки / .zip с записями ПК участников")
    parser.add_argument("--pc-calibrations", nargs="*", default=None, help="Отдельные калибровочные CSV/папки ПК")
    parser.add_argument("--snn-cpu-dir", type=Path, default=Path("runs/m100_cpu_altai"))
    parser.add_argument("--snn-hybrid-dir", type=Path, default=Path("runs/m100_cpu_hybrid_v2"))
    parser.add_argument("--onnx-python", type=Path, default=None)
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--skip-gru", action="store_true")
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--seq-epochs", type=int, default=25)
    parser.add_argument("--transformer-epochs", type=int, default=20)
    parser.add_argument("--transformer-window", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started = time.perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    print(f"Using device for PyTorch models: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    args.output.mkdir(parents=True, exist_ok=True)
    models_dir = args.output / "models"
    preds_dir = args.output / "predictions"
    pc_1m_dir = args.output / "pc_inputs_1min"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка сплитов и калибровка T_base (без утечки в test/pc)
    raw_train = load_m100_segments(args.data / "train.parquet")
    raw_val = load_m100_segments(args.data / "val.parquet")
    raw_test_time = load_m100_segments(args.data / "test_time.parquet")
    raw_test_nodes = load_m100_segments(args.data / "test_nodes.parquet")

    train_baselines = fit_train_baselines(raw_train)
    train_segs = apply_baselines(raw_train, train_baselines)
    val_segs = apply_baselines(raw_val, train_baselines)
    test_time_segs = apply_baselines(raw_test_time, train_baselines)
    test_nodes_segs, test_nodes_cal_manifest = calibrate_prefix_segments(raw_test_nodes, split_name="test_nodes")

    pc_sources = args.pc_sources if args.pc_sources is not None else discover_default_pc_sources()
    pc_segs, pc_manifest, pc_cal_manifest = load_pc_segments(
        pc_sources,
        pc_calibrations=args.pc_calibrations,
        pc_out_dir=pc_1m_dir,
    )
    cal_manifest = test_nodes_cal_manifest + pc_cal_manifest
    if pc_manifest:
        with open(args.output / "pc_sessions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(pc_manifest[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(pc_manifest)
    if cal_manifest:
        with open(args.output / "calibration_manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(cal_manifest[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(cal_manifest)
        (args.output / "calibration_manifest.json").write_text(json.dumps(cal_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"Loaded segments: train={len(train_segs)}, val={len(val_segs)}, "
        f"test_time={len(test_time_segs)}, test_nodes={len(test_nodes_segs)}, pc={len(pc_segs)}"
    )

    # 2. Медианы и статистики нормализации считаются СТРОГО на train после вычитания T_base
    train_rel_all = np.vstack([segment_relative_values(s) for s in train_segs])
    v_fill = np.nanmedian(train_rel_all, axis=0)
    v_fill = np.where(np.isfinite(v_fill), v_fill, 0.0).astype(np.float64)

    tr_feats = [build_causal_segment_features(s, v_fill) for s in train_segs]
    val_feats = [build_causal_segment_features(s, v_fill) for s in val_segs]

    x_obs_all = np.vstack([s.obs_mask for s in train_segs])
    dx_obs_all = np.vstack([f["obs_delta"] > 0.5 for f in tr_feats])
    x_ff_all = np.vstack([f["x_ffill"] for f in tr_feats])
    dx_ff_all = np.vstack([f["dx_ffill"] for f in tr_feats])

    x_mean = np.array([float(x_ff_all[x_obs_all[:, j], j].mean()) for j in range(3)], dtype=np.float64)
    x_std = np.array([1.0 if (s := float(x_ff_all[x_obs_all[:, j], j].std())) <= 1e-6 else s for j in range(3)], dtype=np.float64)
    dx_mean = np.array([float(dx_ff_all[dx_obs_all[:, j], j].mean()) for j in range(3)], dtype=np.float64)
    dx_std = np.array([1.0 if (s := float(dx_ff_all[dx_obs_all[:, j], j].std())) <= 1e-6 else s for j in range(3)], dtype=np.float64)

    y_tr_valid = np.concatenate([s.target_delta_cpu[s.target_valid_cpu] for s in train_segs])
    y_sc = float(np.std(y_tr_valid))
    preproc = {
        "v_fill": v_fill,
        "x_mean": x_mean,
        "x_std": x_std,
        "dx_mean": dx_mean,
        "dx_std": dx_std,
        "y_scale": np.asarray([y_sc if y_sc > 1e-6 else 1.0], dtype=np.float64),
        "train_t_base_devices": np.asarray(sorted(train_baselines)),
        "train_t_base_values": np.asarray([train_baselines[d] for d in sorted(train_baselines)], dtype=np.float64),
    }
    np.savez_compressed(models_dir / "preprocessing.npz", **preproc)

    X_tr_gbdt = np.vstack([f["x_gbdt"] for f in tr_feats])
    X_tr_lin = np.vstack([make_scaled_linear_matrix(f, x_mean, x_std, dx_mean, dx_std) for f in tr_feats])
    X_val_lin = np.vstack([make_scaled_linear_matrix(f, x_mean, x_std, dx_mean, dx_std) for f in val_feats])
    Y_tr = np.concatenate([s.target_delta_cpu for s in train_segs])
    M_tr = np.concatenate([s.target_valid_cpu for s in train_segs])
    Y_val = np.concatenate([s.target_delta_cpu for s in val_segs])
    M_val = np.concatenate([s.target_valid_cpu for s in val_segs])

    splits_map: dict[str, list[TelemetrySegment]] = {
        "val": val_segs,
        "test_time": test_time_segs,
        "test_nodes": test_nodes_segs,
    }
    if pc_segs:
        splits_map["pc"] = pc_segs

    val_summary: dict[str, Any] = {}
    trained_meta: dict[str, Any] = {}

    def _emit_model_predictions(
        model_name: str,
        family: str,
        predict_segs_fn,
        extra_meta: dict[str, Any],
        *,
        version_override: str | None = None,
    ) -> None:
        m_ver = version_override or args.model_version
        val_preds = predict_segs_fn(val_segs)
        val_metrics = _evaluate_validation_only(val_segs, val_preds)
        val_summary[model_name] = {
            "family": family,
            "version": m_ver,
            "val": val_metrics,
        }
        trained_meta[model_name] = {"family": family, "version": m_ver, **extra_meta, "val": val_metrics}
        print(
            f"[val] {model_name:18s} | pairs={val_metrics['pairs']} | "
            f"CPU MAE={val_metrics['mae']:.4f}°C RMSE={val_metrics['rmse']:.4f}°C | "
            f"bias={val_metrics['bias']:+.4f}"
        )
        for s_name, seg_list in splits_map.items():
            p_list = val_preds if s_name == "val" else predict_segs_fn(seg_list)
            save_unified_predictions_parquet(
                preds_dir / model_name / f"{s_name}.parquet",
                seg_list,
                p_list,
                model_name=model_name,
                model_version=m_ver,
            )

    # 3. Планка persistence (Δ̂ = 0)
    _emit_model_predictions(
        "persistence",
        "Δ=0 (планка)",
        lambda slist: [np.zeros(len(s.values_raw), dtype=np.float64) for s in slist],
        {"rule": "zero_delta"},
    )

    # 4. Ridge (подбор alpha строго по validation RMSE)
    xf = X_tr_lin[M_tr]
    yf = Y_tr[M_tr]
    xv = X_val_lin[M_val]
    yv = Y_val[M_val]
    best_a, best_r, best_ridge = RIDGE_ALPHAS[0], float("inf"), None
    for a in RIDGE_ALPHAS:
        reg = Ridge(alpha=float(a), random_state=args.seed)
        reg.fit(xf, yf)
        rmse_v = float(np.sqrt(np.mean((reg.predict(xv) - yv) ** 2)))
        if rmse_v < best_r:
            best_r, best_a, best_ridge = rmse_v, float(a), reg
    joblib.dump({"model": best_ridge, "alpha": best_a, "features": CPU_PROTOCOL_FEATURES}, models_dir / "ridge.joblib")

    def _predict_ridge(slist: list[TelemetrySegment]) -> list[np.ndarray]:
        return [
            best_ridge.predict(
                make_scaled_linear_matrix(build_causal_segment_features(s, v_fill), x_mean, x_std, dx_mean, dx_std)
            )
            for s in slist
        ]

    _emit_model_predictions("ridge", "Линейная (Ridge)", _predict_ridge, {"alpha": best_a})

    # 5. HistGradientBoostingRegressor (MSE / MAE)
    for loss_arg, m_key, fam_label in (
        ("squared_error", "histgbdt_mse", "Бустинг (HistGBDT MSE)"),
        ("absolute_error", "histgbdt_mae", "Бустинг (HistGBDT MAE)"),
    ):
        gbdt_params = {
            "loss": loss_arg,
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
            "l2_regularization": 1.0,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 20,
            "random_state": args.seed,
        }
        est = HistGradientBoostingRegressor(**gbdt_params)
        est.fit(X_tr_gbdt[M_tr], Y_tr[M_tr])
        joblib.dump({"model": est, "params": gbdt_params, "features": CPU_PROTOCOL_FEATURES}, models_dir / f"{m_key}.joblib")

        def _predict_gbdt(slist: list[TelemetrySegment], model_ref=est) -> list[np.ndarray]:
            return [model_ref.predict(build_causal_segment_features(s, v_fill)["x_gbdt"]) for s in slist]

        _emit_model_predictions(m_key, fam_label, _predict_gbdt, {"n_iter": int(est.n_iter_), **gbdt_params})

    # 6. GRU и LSTM (MSE / MAE)
    for arch, skip_flag in (("gru", args.skip_gru), ("lstm", args.skip_lstm)):
        if skip_flag:
            continue
        for loss_arg in ("mse", "mae"):
            m_key = f"{arch}_{loss_arg}"
            rnn_m, ys, rnn_info = train_recurrent_classic(
                train_segs,
                val_segs,
                preproc,
                device,
                arch=arch,
                loss_type=loss_arg,
                max_epochs=args.seq_epochs,
                seed=args.seed,
            )
            torch.save({"state_dict": rnn_m.state_dict(), "config": rnn_info, "y_scale": ys}, models_dir / f"{m_key}.pt")
            _emit_model_predictions(
                m_key,
                f"Рекуррентная ({arch.upper()} {loss_arg.upper()})",
                lambda slist, rm=rnn_m: predict_recurrent_segments(rm, slist, preproc),
                rnn_info,
            )

    # 7. Каузальный Temporal Transformer (MSE / MAE)
    if not args.skip_transformer:
        for loss_arg in ("mse", "mae"):
            m_key = f"transformer_{loss_arg}"
            trf_m, ys, trf_info = train_transformer_classic(
                train_segs,
                val_segs,
                preproc,
                device,
                loss_type=loss_arg,
                window=args.transformer_window,
                max_epochs=args.transformer_epochs,
                seed=args.seed,
            )
            torch.save({"state_dict": trf_m.state_dict(), "config": trf_info, "y_scale": ys}, models_dir / f"{m_key}.pt")
            trf_m = trf_m.to(device)
            _emit_model_predictions(
                m_key,
                f"Трансформер (Transformer {loss_arg.upper()})",
                lambda slist, tm=trf_m: predict_transformer_segments(tm, slist, preproc, device=device),
                trf_info,
            )
            trf_m.cpu()

    # 8. Модели SNN Ромы на том же CPU-протоколе (m100_cpu_altai и m100_cpu_hybrid_v2)
    if args.snn_cpu_dir.exists():
        run_cpu_meta = json.loads((args.snn_cpu_dir / "run.json").read_text(encoding="utf-8"))
        _check_snn_run_alignment(run_cpu_meta, train_baselines, args.snn_cpu_dir)
        _emit_model_predictions(
            "m100_cpu_altai",
            "Спайковая SNN (AltAILIF)",
            lambda slist: predict_snn_cpu_altai_segments(args.snn_cpu_dir, slist),
            {"source_run": str(args.snn_cpu_dir), "branch": run_cpu_meta.get("branch")},
            version_override="knp-cpu-altai",
        )

    if args.snn_hybrid_dir.exists():
        run_hyb_meta = json.loads((args.snn_hybrid_dir / "run.json").read_text(encoding="utf-8"))
        _check_snn_run_alignment(run_hyb_meta, train_baselines, args.snn_hybrid_dir)
        _emit_model_predictions(
            "m100_cpu_hybrid_v2",
            "Гибрид CNN+SNN (v2, ONNX+AltAI)",
            lambda slist: predict_snn_hybrid_v2_segments(args.snn_hybrid_dir, slist, onnx_python=args.onnx_python),
            {
                "source_run": str(args.snn_hybrid_dir),
                "branch": run_hyb_meta.get("branch"),
                "best_epoch_selection": "qat by validation RMSE",
            },
            version_override="knp-cpu-hybrid-v2",
        )

    # 9. Проверка согласованности протокола по всем моделям (метрики считаются только для val)
    parity = assert_protocol_parity(preds_dir, list(val_summary), split="val", compute_persistence=True)
    for extra_split in ("test_time", "test_nodes", *(("pc",) if pc_segs else ())):
        assert_protocol_parity(preds_dir, list(val_summary), split=extra_split, compute_persistence=False)
    print(f"[parity] val verified: pairs={parity['pairs']}, pers_mae={parity['persistence']['mae']:.5f}")

    versions = {
        "model_version": args.model_version,
        "git_commit": _git_head_short(),
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pyarrow": pa.__version__,
        "protocol_features": list(CPU_PROTOCOL_FEATURES),
        "feature_vector_9": [
            *CPU_PROTOCOL_FEATURES,
            *(f"d1_{c}" for c in CPU_PROTOCOL_FEATURES),
            *(f"obs_{c}" for c in CPU_PROTOCOL_FEATURES),
        ],
        "calibration_rule": {
            "version": CALIBRATION_RULE_VERSION,
            "window_minutes": CALIBRATION_WINDOW_MINUTES,
            "min_observations": MIN_CALIBRATION_OBS,
        },
        "protocol_parity_val": parity,
        "models": trained_meta,
    }
    (models_dir / "model_versions.json").write_text(json.dumps(versions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "validation_summary.json").write_text(json.dumps({"models": val_summary, "parity": parity}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_bundle_docs(args.output, val_summary, pc_manifest, cal_manifest, versions)

    # Формат прогнозов в пакете
    fmt_src = ROOT / "packages" / "knp_forecast" / "docs" / "PREDICTIONS_FORMAT.md"
    if fmt_src.exists():
        (args.output / "PREDICTIONS_FORMAT.md").write_text(fmt_src.read_text(encoding="utf-8"), encoding="utf-8")

    zip_path = args.output.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(args.output.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(args.output.parent))

    print(f"\nГотово за {time.perf_counter() - started:.1f} с.")
    print(f"Пакет сохранён: {args.output}")
    print(f"Архив для облачного диска: {zip_path}")


if __name__ == "__main__":
    main()
