"""Воспроизводимое обучение классических моделей сравнения на выборке M100 (апрель 2022)
и сохранение прогнозов в едином формате (validation, test_time, test_nodes, pc).

Модели:
- persistence: планка «температура не изменится» (Δ̂ = 0)
- ridge: линейная Ridge-регрессия (подбор alpha строго по validation)
- histgbdt_mse: HistGradientBoostingRegressor(loss="squared_error")
- histgbdt_mae: HistGradientBoostingRegressor(loss="absolute_error")
- gru_mse / gru_mae: потоковая рекуррентная сеть GRU (PyTorch) по тем же общим признакам
- lstm_mse / lstm_mae: потоковая рекуррентная сеть LSTM (PyTorch) по тем же общим признакам
- transformer_mse / transformer_mae: каузальный Temporal Transformer (PyTorch) по тем же признакам

Признаки: строго 10 общих датчиков единого формата v1.0, присутствующих в M100
и на компьютерах участников:
  x(t), Δx(t) = x(t) - x(t-1), obs_mask(t).
Без подглядывания в test: обучение строго на train.parquet (1–18 апреля), выбор
гиперпараметров и подсчёт метрик — строго на val.parquet (19–22 апреля). На test_time,
test_nodes и записях ПК выполняется только инференс и запись файлов прогнозов.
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
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import sklearn
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[3]
UNIFIED_FORMAT_DIR = Path(os.environ.get("UNIFIED_FORMAT_DIR") or ROOT / "unified_format")
if (UNIFIED_FORMAT_DIR / "unified_format.py").exists() and str(UNIFIED_FORMAT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_FORMAT_DIR))
import unified_format as uf  # noqa: E402

COMMON_FEATURES: tuple[str, ...] = (
    "cpu_temp_c",
    "cpu_temp_max_c",
    "cpu_util_pct",
    "mem_used_pct",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_util_pct",
    "gpu_clock_mhz",
    "cpu_power_w",
    "gpu_throttle_reasons",
)
TARGETS: tuple[str, ...] = ("cpu_temp_c", "gpu_temp_c")
TARGET_COLS: tuple[str, ...] = ("target_cpu_temp_c", "target_gpu_temp_c")
TARGET_FEAT_IDX: tuple[int, int] = (0, 4)
GPU_FEAT_IDX: tuple[int, ...] = (4, 5, 6, 7, 9)

UNIFIED_MEAN_FILLED: tuple[str, ...] = tuple(f for f in uf.FILLED if f in COMMON_FEATURES)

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
    timestamps_ms: np.ndarray       # (T,) int64 UTC ms
    stages: tuple[str, ...]
    values_raw: np.ndarray          # (T, 10) float64, NaN при пропусках
    obs_mask: np.ndarray            # (T, 10) bool
    target_next: np.ndarray         # (T, 2) float64, NaN если цели нет
    target_delta: np.ndarray        # (T, 2) float64, NaN если нет пары
    target_valid: np.ndarray        # (T, 2) bool


def _parse_ts_ms(ts_list: list[str]) -> np.ndarray:
    arr = pa.array(ts_list, type=pa.string())
    return arr.cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()


def _fmt_ts_utc(ms: int) -> str:
    sec, rem = divmod(int(ms), 1000)
    del rem
    t = dt.datetime.fromtimestamp(sec, tz=dt.timezone.utc)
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
        out[mask] = vals[mask]
    return out


def _segments_from_arrays(
    session_id: str,
    device_id: str,
    source: str,
    ts_str: list[str],
    ts_ms: np.ndarray,
    stages: list[str],
    vals: np.ndarray,
    tgt_next: np.ndarray,
) -> list[TelemetrySegment]:
    """Разбивает один ряд устройства на непрерывные 60-секундные сегменты."""
    if len(ts_ms) == 0:
        return []
    order = np.argsort(ts_ms, kind="stable")
    ts_ms = ts_ms[order]
    ts_str = [ts_str[i] for i in order]
    stages = [stages[i] for i in order]
    vals = vals[order]
    tgt_next = tgt_next[order]

    breaks = np.flatnonzero(np.diff(ts_ms) != 60_000) + 1
    groups = np.split(np.arange(len(ts_ms)), breaks)
    segs: list[TelemetrySegment] = []
    for k, g in enumerate(groups):
        if len(g) < 2:
            continue
        sub_vals = vals[g]
        sub_obs = np.isfinite(sub_vals)
        sub_tgt = tgt_next[g]
        cur_tgt = sub_vals[:, list(TARGET_FEAT_IDX)]
        t_valid = np.isfinite(cur_tgt) & np.isfinite(sub_tgt)
        t_delta = np.where(t_valid, sub_tgt - cur_tgt, np.nan)
        sid = session_id if len(groups) == 1 else f"{session_id}__seg{k}"
        segs.append(
            TelemetrySegment(
                session_id=sid,
                device_id=device_id,
                source=source,
                timestamps_str=tuple(ts_str[i] for i in g),
                timestamps_ms=ts_ms[g].astype(np.int64),
                stages=tuple(stages[i] for i in g),
                values_raw=sub_vals.astype(np.float64),
                obs_mask=sub_obs,
                target_next=sub_tgt.astype(np.float64),
                target_delta=t_delta.astype(np.float64),
                target_valid=t_valid,
            )
        )
    return segs


def load_m100_segments(parquet_path: Path) -> list[TelemetrySegment]:
    """Читает Parquet выборки M100 и режет по узлам и непрерывным минутным сегментам."""
    table = pq.read_table(parquet_path)
    ts_raw = table["timestamp"].to_pylist()
    ts_str = [str(s) for s in ts_raw]
    ts_ms = _parse_ts_ms(ts_str)
    devs = [str(d) for d in table["device_id"].to_pylist()]
    srcs = [str(s) if s is not None else "m100" for s in table["source"].to_pylist()]
    stages_raw = table["stage"].to_pylist()
    stages = ["" if s is None else str(s) for s in stages_raw]

    vals = np.column_stack([_to_float_col(table[c]) for c in COMMON_FEATURES])
    tgt_next = np.column_stack([_to_float_col(table[c]) for c in TARGET_COLS])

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
                tgt_next=tgt_next[ii],
            )
        )
    return segs


def _parse_iso_ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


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
            for f in uf.FEATURES + list(TARGET_COLS):
                v = uf.num(raw_row.get(f, ""))
                m[f] = np.nan if v is None else float(v)
            out.append(m)
        if "target_cpu_temp_c" not in header:
            for i, m in enumerate(out):
                nxt = out[i + 1] if i + 1 < len(out) else None
                same_next = (
                    nxt is not None
                    and nxt["device_id"] == m["device_id"]
                    and (uf.parse_ts(nxt["timestamp"]) - uf.parse_ts(m["timestamp"])).total_seconds() == 60
                )
                m["target_cpu_temp_c"] = nxt["cpu_temp_c"] if same_next else np.nan
                m["target_gpu_temp_c"] = nxt["gpu_temp_c"] if same_next else np.nan
        return out

    # Шаг 1 с -> 1-минутная сетка через канонический unified_format.to_minute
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
        for f in uf.FEATURES + list(TARGET_COLS):
            v = uf.num(row_str.get(f, ""))
            m[f] = np.nan if v is None else float(v)
        out_rows.append(m)
    return out_rows


def discover_default_pc_sources() -> list[str]:
    """Ищет записи ПК в каталогах монорепозитория (`data/demo`, `packages/realtime_features/examples`)."""
    candidates = [
        *sorted((ROOT / "data" / "demo").glob("*.csv")),
        *sorted((ROOT / "packages" / "realtime_features" / "examples").glob("*.csv")),
    ]
    return [str(p) for p in candidates if p.is_file() and not p.name.endswith("_1min.csv")]


def load_pc_segments(pc_sources: list[str], pc_out_dir: Path | None = None) -> tuple[list[TelemetrySegment], list[dict[str, Any]]]:
    """Загружает и конвертирует в 1-минутные сегменты записи ПК из CSV, папок и zip-архивов."""
    raw_items: list[tuple[str, str]] = []
    for item in pc_sources:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Не найден источник записей ПК: {p}")
        if p.is_dir():
            for cp in sorted(p.rglob("*.csv")):
                if cp.name.endswith("_1min.csv"):
                    continue
                raw_items.append((cp.stem, cp.read_text(encoding="utf-8")))
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith(".csv") and not n.endswith("_1min.csv"):
                        raw_items.append((Path(n).stem, z.read(n).decode("utf-8")))
        elif p.suffix.lower() == ".csv":
            raw_items.append((p.stem, p.read_text(encoding="utf-8")))

    if pc_out_dir is not None:
        pc_out_dir.mkdir(parents=True, exist_ok=True)

    segments: list[TelemetrySegment] = []
    manifest: list[dict[str, Any]] = []
    seen_sessions: set[str] = set()

    for stem, text in raw_items:
        rows_1m = convert_pc_csv_text_to_minute_rows(text)
        if len(rows_1m) < 5:
            continue
        session_name = stem
        if session_name in seen_sessions:
            continue
        seen_sessions.add(session_name)

        if pc_out_dir is not None:
            out_csv = pc_out_dir / f"{session_name}_1min.csv"
            formatted_rows = []
            for r in rows_1m:
                row_fmt = {
                    "timestamp": r["timestamp"],
                    "device_id": r["device_id"],
                    "source": r["source"],
                    "stage": r["stage"],
                }
                for k in uf.FEATURES + list(TARGET_COLS):
                    val = r.get(k, np.nan)
                    row_fmt[k] = uf.fmt(k, None if (val is None or (isinstance(val, float) and math.isnan(val))) else float(val))
                formatted_rows.append(row_fmt)
            uf.write_csv(out_csv, formatted_rows, targets=True)

        ts_str = [r["timestamp"] for r in rows_1m]
        ts_ms = _parse_ts_ms(ts_str)
        devs = [r["device_id"] for r in rows_1m]
        srcs = [r["source"] for r in rows_1m]
        stages = [r["stage"] for r in rows_1m]
        vals = np.array([[float(r[f]) for f in COMMON_FEATURES] for r in rows_1m], dtype=np.float64)
        tgts = np.array([[float(r[c]) for c in TARGET_COLS] for r in rows_1m], dtype=np.float64)

        segs_s = _segments_from_arrays(session_name, devs[0], srcs[0], ts_str, ts_ms, stages, vals, tgts)
        segments.extend(segs_s)
        cpu_pairs = sum(int(s.target_valid[:, 0].sum()) for s in segs_s)
        gpu_pairs = sum(int(s.target_valid[:, 1].sum()) for s in segs_s)
        manifest.append(
            {
                "session_id": session_name,
                "device_id": devs[0],
                "minutes": len(rows_1m),
                "cpu_pairs": cpu_pairs,
                "gpu_pairs": gpu_pairs,
                "start_utc": ts_str[0],
                "end_utc": ts_str[-1],
            }
        )
    return segments, manifest


def build_causal_segment_features(seg: TelemetrySegment, v_fill: np.ndarray) -> dict[str, np.ndarray]:
    """Строит каузальные общие признаки (T, 30) без утечки через границы сегмента."""
    t_len, n_feat = seg.values_raw.shape
    obs = seg.obs_mask  # (T, 10)

    # Вариант с NaN для HistGBDT (без протягивания пропусков за лимит)
    dx_raw = np.full((t_len, n_feat), np.nan, dtype=np.float64)
    if t_len > 1:
        valid_d = obs[1:] & obs[:-1]
        dx_raw[1:] = np.where(valid_d, seg.values_raw[1:] - seg.values_raw[:-1], np.nan)
    x_gbdt = np.hstack([seg.values_raw, dx_raw, obs.astype(np.float64)])

    # Строго каузальный ffill от train median v_fill для Ridge и GRU
    x_ffill = np.empty((t_len, n_feat), dtype=np.float64)
    cur = np.asarray(v_fill, dtype=np.float64).copy()
    for t in range(t_len):
        m = obs[t]
        row = cur.copy()
        row[m] = seg.values_raw[t, m]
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
    """Нормализует непрерывные признаки [x, dx] с занулением отсутствующих датчиков + бинарный obs_mask.

    Зануление отсутствующих датчиков в пространстве (x - mean) / std предотвращает взрыв
    линейной модели на узлах без GPU (например, m100-796).
    """
    xs = ((feats["x_ffill"] - x_mean) / x_std) * feats["obs"]
    dxs = ((feats["dx_ffill"] - dx_mean) / dx_std) * feats["obs_delta"]
    return np.hstack([xs, dxs, feats["obs"]])


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Считает MAE и RMSE в °C и отношения к планке «температура не изменится» (Δ=0)."""
    err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err**2)))
    mae0 = float(np.abs(yt).mean())
    rmse0 = float(np.sqrt(np.mean(yt**2)))
    return {
        "pairs": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "mae0": mae0,
        "rmse0": rmse0,
        "mae_ratio": mae / mae0 if mae0 > 0 else float("nan"),
        "rmse_ratio": rmse / rmse0 if rmse0 > 0 else float("nan"),
        "mae_skill_pct": (1.0 - mae / mae0) * 100.0 if mae0 > 0 else float("nan"),
        "rmse_skill_pct": (1.0 - rmse / rmse0) * 100.0 if rmse0 > 0 else float("nan"),
    }


def _apply_gpu_drop_aug(xb: torch.Tensor, mb: torch.Tensor, p: float = 0.15) -> None:
    """Аугментация отсутствующего GPU (как на m100-796): зануляет GPU-признаки и GPU-цель."""
    drop_gpu = torch.rand(xb.shape[0], device=xb.device) < p
    if bool(torch.any(drop_gpu)):
        mb[drop_gpu, ..., 1] = False
        for gi in GPU_FEAT_IDX:
            xb[drop_gpu, ..., gi] = 0.0
            xb[drop_gpu, ..., 10 + gi] = 0.0
            xb[drop_gpu, ..., 20 + gi] = 0.0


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
    key = "rmse" if loss_type == "mse" else "mae"
    return 0.5 * (float(metrics["cpu_temp_c"][key]) + float(metrics["gpu_temp_c"][key]))


class RecurrentClassicForecaster(nn.Module):
    """Потоковая рекуррентная сеть (GRU или LSTM) на 30 общих каузальных признаках -> 2 цели."""

    def __init__(
        self,
        arch: str = "gru",
        in_dim: int = 30,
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
        self.head = nn.Linear(hidden, 2)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.drop(self.norm(out)))


class GRUClassicForecaster(RecurrentClassicForecaster):
    """Обратно совместимая обёртка GRUClassicForecaster."""

    def __init__(self, in_dim: int = 30, hidden: int = 64, layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__(arch="gru", in_dim=in_dim, hidden=hidden, layers=layers, dropout=dropout)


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
) -> tuple[RecurrentClassicForecaster, np.ndarray, dict[str, Any]]:
    """Обучает потоковую GRU/LSTM на train с ранней остановкой по validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_scale = preproc["y_scale"].astype(np.float32)
    tr_xs = [_segment_scaled_tensor(s, preproc) for s in train_segs]
    tr_ys = [torch.from_numpy(np.nan_to_num(s.target_delta, nan=0.0).astype(np.float32) / y_scale) for s in train_segs]
    tr_ms = [torch.from_numpy(s.target_valid) for s in train_segs]
    val_xs = [_segment_scaled_tensor(s, preproc) for s in val_segs]

    eligible = [i for i, x in enumerate(tr_xs) if len(x) >= window]
    seg_weights = np.array([len(tr_xs[i]) - window + 1 for i in eligible], dtype=np.float64)
    seg_weights /= seg_weights.sum()

    model = RecurrentClassicForecaster(arch=arch, in_dim=30, hidden=hidden, layers=layers, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    steps_per_epoch = 250
    y_scale_gpu = torch.from_numpy(y_scale).to(device)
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
            _apply_gpu_drop_aug(xb, mb, p=0.15)

            opt.zero_grad()
            pred = model(xb)[:, warmup:, :]
            loss = _masked_reg_loss(pred, yb[:, warmup:, :], mb[:, warmup:, :], loss_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())

        sched.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for vx in val_xs:
                vp = model(vx.unsqueeze(0).to(device))[0] * y_scale_gpu
                val_preds.append(vp.cpu().numpy().astype(np.float64))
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
    ys = preproc["y_scale"].astype(np.float64)
    out: list[np.ndarray] = []
    with torch.no_grad():
        for seg in segs:
            x = _segment_scaled_tensor(seg, preproc)
            pr = model(x.unsqueeze(0))[0].cpu().numpy().astype(np.float64) * ys[None, :]
            out.append(pr)
    return out


class TransformerClassicForecaster(nn.Module):
    """Каузальный оконный Temporal Transformer по (B, W, 30) -> (B, 2)."""

    def __init__(
        self,
        in_dim: int = 30,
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
        self.head = nn.Linear(d_model * 2, 2)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def _causal_padding_mask(self, pad_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Единая каузальная + padding маска (B*nhead, W, W) без полностью замаскированных строк (защита от NaN)."""
        bsz, w_len = pad_mask.shape
        device = pad_mask.device
        upper = torch.triu(torch.ones((w_len, w_len), dtype=torch.bool, device=device), diagonal=1)
        diag = torch.eye(w_len, dtype=torch.bool, device=device)
        # Для реальных токенов (справа) блокируем будущее и левый паддинг; для padded-строк разрешаем диагональ.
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
        return self.head(self.drop(torch.cat([h_last, h_mean], dim=-1)))


def _build_segment_windows(x_seg: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy скользящие каузальные окна (T, W, C) и pad_mask (T, W) с левым паддингом."""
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
    pad_mask = ~valid_pad.unfold(0, window, 1)  # (T, W) True = паддинг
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
    ys = preproc["y_scale"].astype(np.float64)
    out: list[np.ndarray] = []
    with torch.no_grad():
        for seg in segs:
            x_seg = _segment_scaled_tensor(seg, preproc)
            win_x, pad_mask = _build_segment_windows(x_seg, model.window)
            preds = []
            for st in range(0, len(seg.timestamps_ms), batch_size):
                en = min(st + batch_size, len(seg.timestamps_ms))
                xb = win_x[st:en].to(dev)
                pm = pad_mask[st:en].to(dev)
                preds.append((model(xb, pm).cpu().numpy().astype(np.float64)) * ys[None, :])
            out.append(np.vstack(preds))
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
) -> tuple[TransformerClassicForecaster, np.ndarray, dict[str, Any]]:
    """Обучает каузальный Temporal Transformer на train с ранней остановкой по validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_scale = preproc["y_scale"].astype(np.float32)
    tr_wins: list[tuple[torch.Tensor, torch.Tensor]] = []
    tr_ys: list[torch.Tensor] = []
    tr_ms: list[torch.Tensor] = []
    tr_idx_pairs: list[tuple[int, int]] = []
    for seg_i, seg in enumerate(train_segs):
        x_seg = _segment_scaled_tensor(seg, preproc)
        tr_wins.append(_build_segment_windows(x_seg, window))
        tr_ys.append(torch.from_numpy(np.nan_to_num(seg.target_delta, nan=0.0).astype(np.float32) / y_scale))
        tr_ms.append(torch.from_numpy(seg.target_valid))
        valid_t = np.flatnonzero(seg.target_valid[:, 0] | seg.target_valid[:, 1])
        for ti in valid_t:
            tr_idx_pairs.append((seg_i, int(ti)))

    tr_pairs_arr = np.asarray(tr_idx_pairs, dtype=np.int32)
    val_wins = [_build_segment_windows(_segment_scaled_tensor(s, preproc), window) for s in val_segs]

    model = TransformerClassicForecaster(
        in_dim=30, d_model=d_model, nhead=nhead, layers=layers, window=window, dropout=0.15
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    steps_per_epoch = 250
    tag = f"transformer_{loss_type}"
    y_scale_np = y_scale.astype(np.float64)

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
            _apply_gpu_drop_aug(xb, mb, p=0.15)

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
                    parts.append((model(wx[st:en].to(device), wpm[st:en].to(device)).cpu().numpy().astype(np.float64)) * y_scale_np[None, :])
                val_preds.append(np.vstack(parts))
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


def save_unified_predictions_parquet(
    out_path: Path,
    segs: list[TelemetrySegment],
    pred_deltas_list: list[np.ndarray],
    model_name: str,
    model_version: str,
) -> dict[str, Any]:
    """Сохраняет прогнозы в едином Parquet-формате для val / test_time / test_nodes / pc."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list[Any]] = {c: [] for c in PREDICTION_COLUMNS}

    for seg, p_del in zip(segs, pred_deltas_list):
        t_len = len(seg.timestamps_ms)
        cur_cpu = seg.values_raw[:, TARGET_FEAT_IDX[0]]
        cur_gpu = seg.values_raw[:, TARGET_FEAT_IDX[1]]
        obs_cpu = seg.obs_mask[:, TARGET_FEAT_IDX[0]]
        obs_gpu = seg.obs_mask[:, TARGET_FEAT_IDX[1]]

        for t in range(t_len):
            cols["timestamp"].append(seg.timestamps_str[t])
            cols["target_timestamp"].append(_fmt_ts_utc(int(seg.timestamps_ms[t]) + 60_000))
            cols["device_id"].append(seg.device_id)
            cols["source"].append(seg.source)
            cols["stage"].append(seg.stages[t])
            cols["session_id"].append(seg.session_id)

            c_now = float(cur_cpu[t]) if obs_cpu[t] else None
            c_tgt = float(seg.target_next[t, 0]) if np.isfinite(seg.target_next[t, 0]) else None
            c_td = float(seg.target_delta[t, 0]) if seg.target_valid[t, 0] else None
            c_pd = float(p_del[t, 0]) if (obs_cpu[t] and np.isfinite(p_del[t, 0])) else None
            c_pn = (c_now + c_pd) if (c_now is not None and c_pd is not None) else None
            cols["cpu_temp_c"].append(c_now)
            cols["target_cpu_temp_c"].append(c_tgt)
            cols["pred_cpu_temp_c"].append(c_pn)
            cols["true_delta_cpu_temp_c"].append(c_td)
            cols["pred_delta_cpu_temp_c"].append(c_pd)

            g_now = float(cur_gpu[t]) if obs_gpu[t] else None
            g_tgt = float(seg.target_next[t, 1]) if np.isfinite(seg.target_next[t, 1]) else None
            g_td = float(seg.target_delta[t, 1]) if seg.target_valid[t, 1] else None
            g_pd = float(p_del[t, 1]) if (obs_gpu[t] and np.isfinite(p_del[t, 1])) else None
            g_pn = (g_now + g_pd) if (g_now is not None and g_pd is not None) else None
            cols["gpu_temp_c"].append(g_now)
            cols["target_gpu_temp_c"].append(g_tgt)
            cols["pred_gpu_temp_c"].append(g_pn)
            cols["true_delta_gpu_temp_c"].append(g_td)
            cols["pred_delta_gpu_temp_c"].append(g_pd)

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
        "cpu_valid_targets": sum(int(s.target_valid[:, 0].sum()) for s in segs),
        "gpu_valid_targets": sum(int(s.target_valid[:, 1].sum()) for s in segs),
    }


def _evaluate_validation_only(val_segs: list[TelemetrySegment], pred_deltas: list[np.ndarray]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for j, name in enumerate(TARGETS):
        y_t = np.concatenate([s.target_delta[s.target_valid[:, j], j] for s in val_segs])
        y_p = np.concatenate([p[s.target_valid[:, j], j] for s, p in zip(val_segs, pred_deltas)])
        res[name] = eval_regression_metrics(y_t, y_p)
    res["mean_mae_ratio"] = 0.5 * (res["cpu_temp_c"]["mae_ratio"] + res["gpu_temp_c"]["mae_ratio"])
    res["mean_rmse_ratio"] = 0.5 * (res["cpu_temp_c"]["rmse_ratio"] + res["gpu_temp_c"]["rmse_ratio"])
    return res


def _git_head_short() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _write_bundle_docs(
    out_dir: Path,
    val_summary: dict[str, Any],
    snn_val_ref: dict[str, Any],
    pc_manifest: list[dict[str, Any]],
    versions: dict[str, Any],
) -> None:
    lines = [
        "# T04: Классические модели сравнения на выборке M100 (апрель 2022) — таблица на `validation`\n",
        "- Обучение: `train.parquet` (1–18 апреля 2022, 14 узлов M100).",
        "- Валидация (таблица ниже): `val.parquet` (19–22 апреля 2022, 14 узлов; `80 626` пар CPU, `80 613` пар GPU).",
        "- **Протокол без подглядывания в `test`:** `test_time.parquet`, `test_nodes.parquet` и записи ПК использованы **только** для прямого инференса и сохранения единых файлов прогнозов; их метрики не вычислялись и не использовались при выборе моделей.\n",
        "## Таблица метрик на `validation` (MAE и RMSE в °C)\n",
        "| Модель | Семейство | Версия | CPU MAE (°C) | CPU RMSE (°C) | CPU MAE/MAE₀ | CPU RMSE/RMSE₀ | GPU MAE (°C) | GPU RMSE (°C) | GPU MAE/MAE₀ | GPU RMSE/RMSE₀ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    all_rows = []
    for name, info in val_summary.items():
        all_rows.append((name, info["family"], info["version"], info["val"]))
    for name, info in snn_val_ref.items():
        all_rows.append((name, info["family"], info["version"], info["val"]))

    for name, fam, ver, v in all_rows:
        c, g = v["cpu_temp_c"], v["gpu_temp_c"]
        lines.append(
            f"| `{name}` | {fam} | `{ver}` | {c['mae']:.4f} | {c['rmse']:.4f} | {c['mae_ratio']:.4f} | {c['rmse_ratio']:.4f} | "
            f"{g['mae']:.4f} | {g['rmse']:.4f} | {g['mae_ratio']:.4f} | {g['rmse_ratio']:.4f} |"
        )

    saved_model_files = sorted(p.name for p in (out_dir / "models").iterdir() if p.is_file())
    model_names_str = ", ".join(f"`{m}`" for m in val_summary)

    lines.extend(
        [
            "",
            "## Состав сохранённого пакета\n",
            f"- Зафиксированная версия / git commit: `{versions['model_version']}` (`git:{versions['git_commit']}`)",
            "- Скрипт обучения: [`packages/knp_forecast/src/train_m100_classics.py`](../../packages/knp_forecast/src/train_m100_classics.py)",
            f"- Сохранённые модели: `models/` ({', '.join(f'`{f}`' for f in saved_model_files)})",
            "- Файлы прогнозов в едином формате: `predictions/<модель>/{val,test_time,test_nodes,pc}.parquet` (описание столбцов — в `PREDICTIONS_FORMAT.md`)",
            f"- Записи ПК (локально конвертированные `pc2` в шаг 1 мин, всего сессий: {len(pc_manifest)}): `pc_inputs_1min/` и `pc_sessions.csv`",
        ]
    )
    (out_dir / "validation_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # CSV-таблица метрик validation
    csv_rows = []
    for name, fam, ver, v in all_rows:
        c, g = v["cpu_temp_c"], v["gpu_temp_c"]
        csv_rows.append(
            {
                "model": name,
                "family": fam,
                "version": ver,
                "cpu_pairs": c["pairs"],
                "cpu_mae_c": round(c["mae"], 6),
                "cpu_rmse_c": round(c["rmse"], 6),
                "cpu_mae_ratio": round(c["mae_ratio"], 6),
                "cpu_rmse_ratio": round(c["rmse_ratio"], 6),
                "gpu_pairs": g["pairs"],
                "gpu_mae_c": round(g["mae"], 6),
                "gpu_rmse_c": round(g["rmse"], 6),
                "gpu_mae_ratio": round(g["mae_ratio"], 6),
                "gpu_rmse_ratio": round(g["rmse_ratio"], 6),
                "mean_mae_ratio": round(v["mean_mae_ratio"], 6),
                "mean_rmse_ratio": round(v["mean_rmse_ratio"], 6),
            }
        )
    with open(out_dir / "validation_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(csv_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)

    fmt_doc = [
        "# Единый формат файлов прогнозов (Parquet)\n",
        "Все файлы в `predictions/<модель>/{val,test_time,test_nodes,pc}.parquet` имеют одинаковую схему столбцов:\n",
        "| Столбец | Тип | Описание |",
        "|---|---|---|",
        "| `timestamp` | `large_string` | Время входа `t` в UTC (`ГГГГ-ММ-ДДTчч:мм:00Z`) |",
        "| `target_timestamp` | `large_string` | Время прогноза `t + 1 мин` в UTC |",
        "| `device_id` | `large_string` | Идентификатор устройства (`m100-<узел>` или `pc2`) |",
        "| `source` | `large_string` | `m100` или `pc` |",
        "| `stage` | `large_string` | Этап эксперимента на ПК (пусто для M100) |",
        "| `session_id` | `large_string` | Идентификатор непрерывного фрагмента/сессии |",
        "| `cpu_temp_c` | `float64` | Температура CPU в момент `t` (`null` при пропуске) |",
        "| `target_cpu_temp_c` | `float64` | Фактическая температура CPU в `t + 1 мин` (`null` на границе/при пропуске) |",
        "| `pred_cpu_temp_c` | `float64` | Прогноз температуры CPU: `cpu_temp_c(t) + pred_delta_cpu_temp_c` |",
        "| `true_delta_cpu_temp_c` | `float64` | Фактическое изменение `target_cpu_temp_c - cpu_temp_c` |",
        "| `pred_delta_cpu_temp_c` | `float64` | Предсказанное изменение CPU за 1 мин (°C) |",
        "| `gpu_temp_c` | `float64` | Температура GPU в момент `t` (`null`, если GPU отсутствует — например, `m100-796`) |",
        "| `target_gpu_temp_c` | `float64` | Фактическая температура GPU в `t + 1 мин` (`null`, если GPU отсутствует/на границе) |",
        "| `pred_gpu_temp_c` | `float64` | Прогноз температуры GPU (`null`, если `gpu_temp_c` отсутствует) |",
        "| `true_delta_gpu_temp_c` | `float64` | Фактическое изменение GPU за 1 мин (`null`, если нет пары) |",
        "| `pred_delta_gpu_temp_c` | `float64` | Предсказанное изменение GPU за 1 мин (`null`, если `gpu_temp_c` отсутствует) |",
        f"| `model` | `large_string` | Имя модели ({model_names_str}) |",
        "| `model_version` | `large_string` | Зафиксированный тег версии пакета моделей |",
    ]
    (out_dir / "PREDICTIONS_FORMAT.md").write_text("\n".join(fmt_doc) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/m100_apr2022"))
    parser.add_argument("--output", type=Path, default=Path("runs/t04_classics_bundle"))
    parser.add_argument("--pc-sources", nargs="*", default=None, help="CSV / папки / .zip с записями ПК участников")
    parser.add_argument("--snn-benchmark-dir", type=Path, default=Path("runs/m100_benchmark"))
    parser.add_argument("--model-version", default="t04-m100-2022-04-v1")
    parser.add_argument("--skip-gru", action="store_true")
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--seq-epochs", "--gru-epochs", dest="seq_epochs", type=int, default=25)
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

    # 1. Загрузка сплитов строго без подглядывания статистики в test/pc
    train_segs = load_m100_segments(args.data / "train.parquet")
    val_segs = load_m100_segments(args.data / "val.parquet")
    test_time_segs = load_m100_segments(args.data / "test_time.parquet")
    test_nodes_segs = load_m100_segments(args.data / "test_nodes.parquet")

    pc_sources = args.pc_sources if args.pc_sources is not None else discover_default_pc_sources()
    pc_segs, pc_manifest = load_pc_segments(pc_sources, pc_out_dir=pc_1m_dir)
    if pc_manifest:
        with open(args.output / "pc_sessions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(pc_manifest[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(pc_manifest)

    print(
        f"Loaded segments: train={len(train_segs)}, val={len(val_segs)}, "
        f"test_time={len(test_time_segs)}, test_nodes={len(test_nodes_segs)}, pc={len(pc_segs)}"
    )

    # 2. Медианы и статистики нормализации считаются СТРОГО на train
    train_vals_all = np.vstack([s.values_raw for s in train_segs])
    v_fill = np.nanmedian(train_vals_all, axis=0)
    v_fill = np.where(np.isfinite(v_fill), v_fill, 0.0).astype(np.float64)

    tr_feats = [build_causal_segment_features(s, v_fill) for s in train_segs]
    val_feats = [build_causal_segment_features(s, v_fill) for s in val_segs]

    x_ff_all = np.vstack([f["x_ffill"] for f in tr_feats])
    dx_ff_all = np.vstack([f["dx_ffill"] for f in tr_feats])
    x_mean = x_ff_all.mean(axis=0)
    x_std = np.where(x_ff_all.std(axis=0) > 1e-6, x_ff_all.std(axis=0), 1.0)
    dx_mean = dx_ff_all.mean(axis=0)
    dx_std = np.where(dx_ff_all.std(axis=0) > 1e-6, dx_ff_all.std(axis=0), 1.0)

    y_scales = []
    for j in range(2):
        y_j = np.concatenate([s.target_delta[s.target_valid[:, j], j] for s in train_segs])
        sc = float(np.std(y_j))
        y_scales.append(sc if sc > 1e-6 else 1.0)
    preproc = {
        "v_fill": v_fill,
        "x_mean": x_mean,
        "x_std": x_std,
        "dx_mean": dx_mean,
        "dx_std": dx_std,
        "y_scale": np.asarray(y_scales, dtype=np.float64),
    }
    np.savez_compressed(models_dir / "preprocessing.npz", **preproc)

    X_tr_gbdt = np.vstack([f["x_gbdt"] for f in tr_feats])
    X_val_gbdt = np.vstack([f["x_gbdt"] for f in val_feats])
    X_tr_lin = np.vstack([make_scaled_linear_matrix(f, x_mean, x_std, dx_mean, dx_std) for f in tr_feats])
    X_val_lin = np.vstack([make_scaled_linear_matrix(f, x_mean, x_std, dx_mean, dx_std) for f in val_feats])
    Y_tr = np.vstack([s.target_delta for s in train_segs])
    M_tr = np.vstack([s.target_valid for s in train_segs])
    Y_val = np.vstack([s.target_delta for s in val_segs])
    M_val = np.vstack([s.target_valid for s in val_segs])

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
    ) -> None:
        val_preds = predict_segs_fn(val_segs)
        val_metrics = _evaluate_validation_only(val_segs, val_preds)
        val_summary[model_name] = {
            "family": family,
            "version": args.model_version,
            "val": val_metrics,
        }
        trained_meta[model_name] = {"family": family, **extra_meta, "val": val_metrics}
        print(
            f"[val] {model_name:14s} | "
            f"CPU MAE={val_metrics['cpu_temp_c']['mae']:.4f}°C RMSE={val_metrics['cpu_temp_c']['rmse']:.4f}°C | "
            f"GPU MAE={val_metrics['gpu_temp_c']['mae']:.4f}°C RMSE={val_metrics['gpu_temp_c']['rmse']:.4f}°C"
        )
        # Сохраняем прогнозы на val и делаем ТОЛЬКО forward-инференс на test_time / test_nodes / pc
        for s_name, seg_list in splits_map.items():
            p_list = val_preds if s_name == "val" else predict_segs_fn(seg_list)
            save_unified_predictions_parquet(
                preds_dir / model_name / f"{s_name}.parquet",
                seg_list,
                p_list,
                model_name=model_name,
                model_version=args.model_version,
            )

    # 3. Планка «температура не изменится» (Δ̂ = 0)
    _emit_model_predictions(
        "persistence",
        "Δ=0 (планка)",
        lambda slist: [np.zeros((len(s.values_raw), 2), dtype=np.float64) for s in slist],
        {"rule": "zero_delta"},
    )

    # 4. Линейная регрессия (Ridge): подбор alpha строго на validation по RMSE
    ridge_models: dict[str, Any] = {}
    ridge_alphas_chosen: dict[str, float] = {}
    for j, t_name in enumerate(TARGETS):
        xf = X_tr_lin[M_tr[:, j]]
        yf = Y_tr[M_tr[:, j], j]
        xv = X_val_lin[M_val[:, j]]
        yv = Y_val[M_val[:, j], j]
        best_a, best_r, best_m = RIDGE_ALPHAS[0], float("inf"), None
        for a in RIDGE_ALPHAS:
            reg = Ridge(alpha=float(a), random_state=args.seed)
            reg.fit(xf, yf)
            rmse_v = float(np.sqrt(np.mean((reg.predict(xv) - yv) ** 2)))
            if rmse_v < best_r:
                best_r, best_a, best_m = rmse_v, float(a), reg
        ridge_models[t_name] = best_m
        ridge_alphas_chosen[t_name] = best_a
    joblib.dump({"models": ridge_models, "alphas": ridge_alphas_chosen, "features": COMMON_FEATURES}, models_dir / "ridge.joblib")

    def _predict_ridge(slist: list[TelemetrySegment]) -> list[np.ndarray]:
        res = []
        for s in slist:
            f = build_causal_segment_features(s, v_fill)
            xs = make_scaled_linear_matrix(f, x_mean, x_std, dx_mean, dx_std)
            p_cpu = ridge_models["cpu_temp_c"].predict(xs)
            p_gpu = ridge_models["gpu_temp_c"].predict(xs)
            res.append(np.column_stack([p_cpu, p_gpu]))
        return res

    _emit_model_predictions("ridge", "Линейная (Ridge)", _predict_ridge, {"alphas": ridge_alphas_chosen})

    # 5. Градиентный бустинг (HistGradientBoostingRegressor MSE и MAE)
    for loss_arg, m_key, fam_label in (
        ("squared_error", "histgbdt_mse", "Бустинг (HistGBDT MSE)"),
        ("absolute_error", "histgbdt_mae", "Бустинг (HistGBDT MAE)"),
    ):
        gbdt_models: dict[str, HistGradientBoostingRegressor] = {}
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
        for j, t_name in enumerate(TARGETS):
            xf = X_tr_gbdt[M_tr[:, j]]
            yf = Y_tr[M_tr[:, j], j]
            est = HistGradientBoostingRegressor(**gbdt_params)
            est.fit(xf, yf)
            gbdt_models[t_name] = est
        joblib.dump({"models": gbdt_models, "params": gbdt_params, "features": COMMON_FEATURES}, models_dir / f"{m_key}.joblib")

        def _predict_gbdt(slist: list[TelemetrySegment], mods=gbdt_models) -> list[np.ndarray]:
            res = []
            for s in slist:
                xg = build_causal_segment_features(s, v_fill)["x_gbdt"]
                res.append(np.column_stack([mods["cpu_temp_c"].predict(xg), mods["gpu_temp_c"].predict(xg)]))
            return res

        _emit_model_predictions(
            m_key,
            fam_label,
            _predict_gbdt,
            {"n_iter": {k: int(v.n_iter_) for k, v in gbdt_models.items()}, **gbdt_params},
        )

    # 6. Потоковые RNN: GRU и LSTM (MSE / MAE)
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
            torch.save(
                {"state_dict": rnn_m.state_dict(), "config": rnn_info, "y_scale": ys},
                models_dir / f"{m_key}.pt",
            )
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
            torch.save(
                {"state_dict": trf_m.state_dict(), "config": trf_info, "y_scale": ys},
                models_dir / f"{m_key}.pt",
            )
            trf_m = trf_m.to(device)
            _emit_model_predictions(
                m_key,
                f"Трансформер (Transformer {loss_arg.upper()})",
                lambda slist, tm=trf_m: predict_transformer_segments(tm, slist, preproc, device=device),
                trf_info,
            )
            trf_m.cpu()

    # 8. Подтягиваем ТОЛЬКО validation-строки спайковых сетей из runs/m100_benchmark для сводки
    snn_val_ref: dict[str, Any] = {}
    for snn_name, fam_lbl in (
        ("pure_altai_m100", "Спайковая SNN (Ветка A, Алтай-2)"),
        ("hybrid_altai_m100", "Гибрид CNN+SNN (Ветка B, Алтай-2)"),
    ):
        sp = args.snn_benchmark_dir / snn_name / "summary.json"
        if sp.exists():
            d = json.loads(sp.read_text(encoding="utf-8"))
            snn_val_ref[snn_name] = {
                "family": fam_lbl,
                "version": "knp-verified",
                "val": d["splits"]["val"],
            }

    versions = {
        "model_version": args.model_version,
        "git_commit": _git_head_short(),
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pyarrow": pa.__version__,
        "common_features": list(COMMON_FEATURES),
        "feature_vector_30": [*(f"{c}" for c in COMMON_FEATURES), *(f"d1_{c}" for c in COMMON_FEATURES), *(f"obs_{c}" for c in COMMON_FEATURES)],
        "models": trained_meta,
    }
    (models_dir / "model_versions.json").write_text(json.dumps(versions, ensure_ascii=False, indent=2) + "\n")
    (args.output / "validation_summary.json").write_text(json.dumps({"models": val_summary, "snn_reference_val": snn_val_ref}, ensure_ascii=False, indent=2) + "\n")
    _write_bundle_docs(args.output, val_summary, snn_val_ref, pc_manifest, versions)

    # Упаковываем готовый к выгрузке на облачный диск zip-архив рядом с папкой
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
