"""Бенчмарк архитектур knp_forecast (Linear-16, Ветка A, Ветка B, ANN-абляция, Seq) на выборке M100 (апрель 2022).

Датасет по умолчанию: data/m100_apr2022/
- train (1-18 апреля, 14 узлов), val (19-22 апреля, 14 узлов)
- test_time (23-30 апреля, 14 узлов — будущее время)
- test_nodes (23-30 апреля, 4 отложенных узла, включая m100-796 без GPU)

При передаче --knp-backend (или KNP_CPU_BACKEND) спайковые модели верифицируются побитово
(0 расхождений) в KNP SingleThreadedCPUBackend.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import altai_hardware as ah
import forecast_metrics as fm
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder

M100_FEATURES: tuple[str, ...] = (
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
M100_TARGETS: tuple[str, ...] = ("cpu_temp_c", "gpu_temp_c")
M100_TARGET_COLS: tuple[str, ...] = ("target_cpu_temp_c", "target_gpu_temp_c")
M100_TARGET_FEAT_IDX: tuple[int, int] = (0, 4)  # cpu_temp_c, gpu_temp_c
M100_GPU_FEAT_IDX: tuple[int, ...] = (4, 5, 6, 7, 9)


@dataclass
class M100Segment:
    """Непрерывный 1-минутный сегмент одного узла M100 без разрывов сетки."""

    device_id: str
    timestamps: np.ndarray  # (T,) int64 UTC ms
    values_raw: np.ndarray  # (T, 10) float32, может содержать NaN
    v_clean: np.ndarray     # (T, 10) float32, строго каузальный ffill от train median
    obs_mask: np.ndarray    # (T, 10) bool
    target_delta: np.ndarray  # (T, 2) float32 (NaN заменены на 0; валидность в target_valid)
    target_valid: np.ndarray  # (T, 2) bool


def _knp_worker_cli() -> None:
    """Изолированный воркер для .venv-knp (без torch): прогоняет сегменты через KNP SingleThreadedCPUBackend."""
    spec_path = Path(sys.argv[2])
    in_npz = Path(sys.argv[3])
    out_npz = Path(sys.argv[4])
    backend = sys.argv[5]
    spec = ah.load_altai_spec(spec_path)
    results: dict[str, np.ndarray] = {}
    with np.load(in_npz, allow_pickle=False) as f:
        for k in sorted(f.files):
            inp = f[k]
            knp_sp = ah.run_knp_altai_network(spec, inp, backend)
            sim_sp, _ = ah.simulate_altai_network(spec, inp)
            mism = int(np.count_nonzero(knp_sp != sim_sp))
            if mism != 0:
                raise RuntimeError(f"KNP vs NumPy mismatch on {k}: {mism}")
            results[k] = knp_sp.astype(np.uint8)
    np.savez_compressed(out_npz, **results)


if len(sys.argv) >= 6 and sys.argv[1] == "--knp-worker":
    _knp_worker_cli()
    raise SystemExit(0)


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from hybrid_model import HybridAltAINetV2, build_hybrid_inputs, decode_with_learned_weights  # noqa: E402
from seq_baselines import build_seq_model_for_dataset, polyak_update  # noqa: E402
from torch_altai import AltAILIFLayer, export_to_altai_spec  # noqa: E402
from torch_losses import NormalizedMAELoss, ZeroAnchorSpikeDecoder, potential_range_loss  # noqa: E402
from train_ablation_baselines import build_causal_delta_windows  # noqa: E402


def _causal_ffill_matrix(values_raw: np.ndarray, v_fill: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Строго каузальное заполнение NaN по времени с сохранением маски наблюдений."""
    obs = np.isfinite(values_raw)
    v_clean = np.empty_like(values_raw, dtype=np.float32)
    cur = np.asarray(v_fill, dtype=np.float32).copy()
    for t in range(len(values_raw)):
        m = obs[t]
        row = cur.copy()
        row[m] = values_raw[t, m]
        v_clean[t] = row
        cur = row
    return v_clean, obs


def load_m100_segments(
    parquet_path: Path,
    v_fill: np.ndarray | None = None,
) -> tuple[list[M100Segment], np.ndarray]:
    """Читает parquet M100 и режет каждый узел на непрерывные минутные сегменты."""
    tbl = pq.read_table(parquet_path)
    devs = np.asarray(tbl["device_id"].to_pylist())
    ts_col = tbl["timestamp"]
    if pa.types.is_string(ts_col.type) or pa.types.is_large_string(ts_col.type):
        ts_ms = pc.strptime(ts_col, format="%Y-%m-%dT%H:%M:%SZ", unit="ms").cast(pa.int64()).to_numpy()
    else:
        ts_ms = ts_col.cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()

    feat_mat = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in M100_FEATURES])
    tgt_mat = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in M100_TARGET_COLS])

    if v_fill is None:
        v_fill = np.array(
            [float(np.nanmedian(feat_mat[:, j])) for j in range(feat_mat.shape[1])],
            dtype=np.float32,
        )

    segments: list[M100Segment] = []
    for dev in sorted(set(devs.tolist())):
        idx = np.flatnonzero(devs == dev)
        order = np.argsort(ts_ms[idx], kind="mergesort")
        idx = idx[order]
        ts_d = ts_ms[idx]
        vals_d = feat_mat[idx]
        tgts_d = tgt_mat[idx]

        breaks = np.flatnonzero(np.diff(ts_d) != 60_000) + 1
        groups = np.split(np.arange(len(idx)), breaks)
        for g in groups:
            if len(g) < 2:
                continue
            raw_g = vals_d[g]
            v_clean, obs = _causal_ffill_matrix(raw_g, v_fill)
            cur_t = raw_g[:, list(M100_TARGET_FEAT_IDX)]
            nxt_t = tgts_d[g]
            valid = np.isfinite(cur_t) & np.isfinite(nxt_t)
            delta = np.where(valid, nxt_t - cur_t, 0.0).astype(np.float32)
            segments.append(
                M100Segment(
                    device_id=dev,
                    timestamps=ts_d[g],
                    values_raw=raw_g,
                    v_clean=v_clean,
                    obs_mask=obs,
                    target_delta=delta,
                    target_valid=valid,
                )
            )
    return segments, v_fill


def compute_m100_stats(train_segs: list[M100Segment]) -> tuple[np.ndarray, np.ndarray]:
    """Считает d_mad (по 10 признакам) и baseline_mae (по 2 целям) строго на train."""
    diffs_list = []
    tgt_deltas_0, tgt_deltas_1 = [], []
    for seg in train_segs:
        d = np.diff(seg.values_raw, axis=0)
        diffs_list.append(d)
        m0 = seg.target_valid[:, 0]
        m1 = seg.target_valid[:, 1]
        if m0.any():
            tgt_deltas_0.append(seg.target_delta[m0, 0])
        if m1.any():
            tgt_deltas_1.append(seg.target_delta[m1, 1])

    all_diffs = np.vstack(diffs_list)
    d_mad = np.zeros(len(M100_FEATURES), dtype=np.float32)
    for j in range(len(M100_FEATURES)):
        col = np.abs(all_diffs[:, j])
        col = col[np.isfinite(col)]
        q90 = float(np.quantile(col, 0.90)) if col.size else 1.0
        d_mad[j] = max(q90, 1e-2)

    b0 = float(np.mean(np.abs(np.concatenate(tgt_deltas_0))))
    b1 = float(np.mean(np.abs(np.concatenate(tgt_deltas_1))))
    return d_mad, np.array([b0, b1], dtype=np.float32)


def encode_m100_telemetry_fast(encoder: TelemetryEncoder, seg: M100Segment) -> np.ndarray:
    """Быстрая NumPy-реализация TelemetryEncoder.encode для сегмента M100 (побитово эквивалентная)."""
    t_len, n_m = seg.values_raw.shape
    out = np.zeros((t_len, encoder.n_inputs), dtype=np.uint8)
    scale = 1.0 - encoder.delta_tolerance
    for j, (code, offset) in enumerate(zip(encoder.codes, encoder._offsets)):
        col = seg.values_raw[:, j].astype(np.float64)
        fin = np.isfinite(col)
        if not fin.any():
            continue
        centers = np.asarray(code.centers, dtype=np.float64)
        n_lvl = len(centers)
        vals_c = np.clip(col[fin], centers[0], centers[-1])
        idx_r = np.searchsorted(centers, vals_c, side="right") - 1
        fin_rows = np.flatnonzero(fin)
        last_mask = idx_r == (n_lvl - 1)
        out[fin_rows[last_mask], offset + n_lvl - 1] = 1
        if (~last_mask).any():
            r_sub = fin_rows[~last_mask]
            j_sub = idx_r[~last_mask]
            v_sub = vals_c[~last_mask]
            reach = encoder.field_radius * (centers[j_sub + 1] - centers[j_sub])
            m1 = v_sub <= centers[j_sub] + reach
            m2 = v_sub >= centers[j_sub + 1] - reach
            out[r_sub[m1], offset + j_sub[m1]] = 1
            out[r_sub[m2], offset + j_sub[m2] + 1] = 1

        # Дельта-нейроны (если и t-1, и t конечны)
        both_fin = fin[1:] & fin[:-1]
        if both_fin.any():
            d_rows = np.flatnonzero(both_fin) + 1
            deltas = col[d_rows] - col[d_rows - 1]
            nz = deltas != 0.0
            d_rows = d_rows[nz]
            deltas = deltas[nz]
            if d_rows.size:
                n_d = len(code.delta_thresholds)
                mag = np.abs(deltas)
                pos_mask = deltas > 0.0
                for k, th in enumerate(code.delta_thresholds):
                    hit = mag >= th * scale
                    if hit.any():
                        h_rows = d_rows[hit]
                        h_pos = pos_mask[hit]
                        out[h_rows[h_pos], offset + n_lvl + k] = 1
                        out[h_rows[~h_pos], offset + n_lvl + n_d + k] = 1
    return out


def verify_knp_segments(
    spec: ah.AltAINetworkSpec,
    seg_inputs: list[np.ndarray],
    tag: str,
    knp_backend: Path | None = None,
) -> tuple[list[np.ndarray], float, int | None]:
    """Прогоняет сегменты через KNP 2.0 (если указан backend) или NumPy-симулятор Алтай-2."""
    backend = str(knp_backend.resolve()) if knp_backend is not None else os.environ.get("KNP_CPU_BACKEND", "")
    if not backend:
        outputs = [ah.simulate_altai_network(spec, inp)[0].astype(np.bool_) for inp in seg_inputs]
        return outputs, 0.0, None

    if not Path(backend).exists():
        raise FileNotFoundError(f"Не найден KNP backend: {backend}")

    try:
        import knp  # noqa: F401
        in_process = True
    except ImportError:
        in_process = False

    if in_process:
        t0 = time.perf_counter()
        outputs = []
        for idx, inp in enumerate(seg_inputs):
            knp_sp = ah.run_knp_altai_network(spec, inp, backend)
            sim_sp, _ = ah.simulate_altai_network(spec, inp)
            mism = int(np.count_nonzero(knp_sp != sim_sp))
            if mism != 0:
                raise RuntimeError(f"KNP vs NumPy mismatch on {tag}[{idx}]: {mism}")
            outputs.append(knp_sp.astype(np.bool_))
        return outputs, round(time.perf_counter() - t0, 2), 0

    knp_py = Path(".venv-knp/bin/python")
    if not knp_py.exists():
        raise RuntimeError(
            "Передан KNP backend, но пакет `knp` не установлен в текущем Python и не найден `.venv-knp/bin/python`"
        )

    tmp_dir = Path("runs/_tmp_m100_knp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    spec_p = tmp_dir / f"{tag}_spec.npz"
    in_p = tmp_dir / f"{tag}_in.npz"
    out_p = tmp_dir / f"{tag}_out.npz"
    ah.save_altai_spec(spec, spec_p)
    np.savez(in_p, **{f"s{i:04d}": np.asarray(arr, dtype=np.uint8) for i, arr in enumerate(seg_inputs)})

    env = dict(os.environ)
    env["KNP_CPU_BACKEND"] = backend
    parts = [str(Path(backend).resolve().parent)]
    if env.get("LD_LIBRARY_PATH"):
        parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(parts)

    t0 = time.perf_counter()
    res = subprocess.run(
        [str(knp_py), str(Path(__file__).resolve()), "--knp-worker", str(spec_p), str(in_p), str(out_p), backend],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    sec = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"KNP worker failed ({tag}):\n{res.stderr}\n{res.stdout}")

    outputs = []
    with np.load(out_p, allow_pickle=False) as f:
        for i in range(len(seg_inputs)):
            outputs.append(f[f"s{i:04d}"].astype(np.bool_))

    for p in (spec_p, in_p, out_p):
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return outputs, sec, 0


def evaluate_m100_predictions(
    segments: list[M100Segment],
    preds_per_seg: list[np.ndarray],
    *,
    per_node: bool = False,
) -> dict[str, Any]:
    """Считает точные метрики по cpu_temp_c и gpu_temp_c только на валидных парах."""
    trues = np.vstack([s.target_delta for s in segments])
    valid = np.vstack([s.target_valid for s in segments])
    preds = np.vstack(preds_per_seg)

    res: dict[str, Any] = {}
    ratios_mae, ratios_rmse = [], []
    for t_idx, name in enumerate(M100_TARGETS):
        m = valid[:, t_idx]
        y_t = trues[m, t_idx].astype(np.float64)
        y_p = preds[m, t_idx].astype(np.float64)
        mae = float(np.abs(y_p - y_t).mean())
        rmse = float(np.sqrt(((y_p - y_t) ** 2).mean()))
        mae0 = float(np.abs(y_t).mean())
        rmse0 = float(np.sqrt((y_t**2).mean()))
        mr = mae / mae0 if mae0 > 0 else float("nan")
        rr = rmse / rmse0 if rmse0 > 0 else float("nan")
        ratios_mae.append(mr)
        ratios_rmse.append(rr)
        res[name] = {
            "pairs": int(m.sum()),
            "mae": mae,
            "rmse": rmse,
            "mae0": mae0,
            "rmse0": rmse0,
            "mae_ratio": mr,
            "rmse_ratio": rr,
        }
    res["mean_mae_ratio"] = float(np.nanmean(ratios_mae))
    res["mean_rmse_ratio"] = float(np.nanmean(ratios_rmse))

    if per_node:
        by_dev: dict[str, dict[str, Any]] = {}
        devs = sorted({s.device_id for s in segments})
        for dev in devs:
            d_segs = [(s, p) for s, p in zip(segments, preds_per_seg) if s.device_id == dev]
            dt = np.vstack([s.target_delta for s, _ in d_segs])
            dv = np.vstack([s.target_valid for s, _ in d_segs])
            dp = np.vstack([p for _, p in d_segs])
            node_d: dict[str, Any] = {}
            for t_idx, name in enumerate(M100_TARGETS):
                m = dv[:, t_idx]
                if not m.any():
                    node_d[name] = {"pairs": 0, "mae": None, "mae_ratio": None}
                    continue
                yt = dt[m, t_idx].astype(np.float64)
                yp = dp[m, t_idx].astype(np.float64)
                mae = float(np.abs(yp - yt).mean())
                mae0 = float(np.abs(yt).mean())
                node_d[name] = {"pairs": int(m.sum()), "mae": mae, "mae0": mae0, "mae_ratio": mae / mae0}
            by_dev[dev] = node_d
        res["per_node"] = by_dev
    return res


def _build_window_store(
    segs: list[M100Segment],
    window: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Упаковывает все сегменты с префиксом (window+1) в компактные тензоры для мгновенного сэмплинга."""
    v_parts, o_parts, idx_list, tgt_list, val_list = [], [], [], [], []
    cursor = 0
    pad_n = window
    for seg in segs:
        v_pad = np.vstack([np.repeat(seg.v_clean[:1], pad_n, axis=0), seg.v_clean])
        o_pad = np.vstack([np.zeros((pad_n, seg.obs_mask.shape[1]), dtype=np.bool_), seg.obs_mask])
        v_parts.append(v_pad)
        o_parts.append(o_pad)

        has_any = seg.target_valid[:, 0] | seg.target_valid[:, 1]
        valid_t = np.flatnonzero(has_any)
        idx_list.append(cursor + valid_t)
        tgt_list.append(seg.target_delta[valid_t])
        val_list.append(seg.target_valid[valid_t])
        cursor += len(v_pad)

    v_all = torch.from_numpy(np.vstack(v_parts).astype(np.float32))
    o_all = torch.from_numpy(np.vstack(o_parts).astype(np.bool_))
    idx_t = torch.from_numpy(np.concatenate(idx_list).astype(np.int64))
    y_t = torch.from_numpy(np.vstack(tgt_list).astype(np.float32))
    m_t = torch.from_numpy(np.vstack(val_list).astype(np.bool_))
    return v_all, o_all, idx_t, y_t, m_t


def _slice_hybrid_batch_torch(
    v_all: torch.Tensor,
    o_all: torch.Tensor,
    starts: torch.Tensor,
    d_mad_t: torch.Tensor,
    v_fill_t: torch.Tensor,
    window: int = 16,
    augment: bool = True,
) -> torch.Tensor:
    """Формирует [B, 10, 4, W] на GPU/CPU, при augment=True моделирует пропуски датчиков и отсутствие GPU."""
    offsets = torch.arange(window + 1, device=starts.device).unsqueeze(0)  # [1, 17]
    pos = starts.unsqueeze(1) + offsets  # [B, 17]
    v_win = v_all[pos].permute(0, 2, 1).clone()  # [B, 10, 17]
    o_win = o_all[pos].permute(0, 2, 1).clone()  # [B, 10, 17]
    bsz, n_m, w1 = v_win.shape

    if augment:
        # 15% батчей: полное отключение GPU-датчиков (моделируем узел вроде m100-796)
        drop_gpu = torch.rand(bsz, device=starts.device) < 0.15
        if bool(torch.any(drop_gpu)):
            for g_i in M100_GPU_FEAT_IDX:
                o_win[drop_gpu, g_i, :] = False
        # 20% батчей: частичные пропуски случайных датчиков
        do_rand = torch.rand(bsz, device=starts.device) < 0.20
        drop_m = (torch.rand((bsz, n_m, 1), device=starts.device) < 0.15) & do_rand.view(bsz, 1, 1)
        o_win = o_win & (~drop_m)

        # Повторный строго каузальный ffill по замаскированным позициям
        cur = torch.where(o_win[:, :, 0], v_win[:, :, 0], v_fill_t.view(1, n_m))
        v_win[:, :, 0] = cur
        for s in range(1, w1):
            cur = torch.where(o_win[:, :, s], v_win[:, :, s], cur)
            v_win[:, :, s] = cur

    dm = d_mad_t.view(1, n_m, 1)
    d_win = torch.clamp((v_win[:, :, 1:] - v_win[:, :, :-1]) / dm, -8.0, 8.0)
    rel_t = torch.clamp((v_win[:, :, 1:] - v_win[:, :, -1:]) / dm, -8.0, 8.0)
    rel_m = torch.clamp((v_win[:, :, 1:] - v_win[:, :, 1:].mean(dim=-1, keepdim=True)) / dm, -8.0, 8.0)
    obs_w = o_win[:, :, 1:].to(torch.float32)
    return torch.stack([d_win, rel_t, rel_m, obs_w], dim=2)


def _predict_host_features_in_chunks(
    segs: list[M100Segment],
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    model_fn,
    window: int = 16,
    chunk_size: int = 8192,
) -> list[np.ndarray]:
    """Последовательно прогоняет сегменты через хост-модель (экономит RAM)."""
    preds_all: list[np.ndarray] = []
    for seg in segs:
        n = len(seg.values_raw)
        seg_out = []
        for s0 in range(0, n, chunk_size):
            idx = np.arange(s0, min(s0 + chunk_size, n))
            x_np = build_hybrid_inputs(seg.values_raw, d_mad, v_fill, idx, window=window)
            seg_out.append(model_fn(x_np))
        preds_all.append(np.vstack(seg_out))
    return preds_all


class HybridM100SNN(nn.Module):
    """Ветка B для M100: Host 1D-CNN (10 признаков) -> 480 бинарных спайков -> 12 AltAILIF (1 ядро Алтай-2)."""

    def __init__(
        self,
        code_in: DeltaOutputCode,
        code_tgt: DeltaOutputCode,
        window: int = 16,
        f_m: int = 16,
        b_bits: int = 3,
        alpha1: float = 1.2,
    ) -> None:
        super().__init__()
        self.host = HybridAltAINetV2(code=code_in, window=window, f_m=f_m, b_bits=b_bits, alpha1=alpha1)
        n_host_sp = len(M100_FEATURES) * f_m * b_bits  # 10 * 16 * 3 = 480 <= 512
        self.snn = AltAILIFLayer(
            in_features=n_host_sp,
            out_features=code_tgt.n_outputs,  # 12
            threshold=1.0,
            leak_rev=False,
            saturate=True,
            do_not_save=True,
            delay=1,
            connectivity_mask=None,
            quantize_weights=False,
            surrogate_k=2.0,
            bias_init=-1.6,
        )
        self.decoder = ZeroAnchorSpikeDecoder.from_output_code(code_tgt)
        self.register_buffer("decoder_w0", self.decoder.weight.detach().clone())
        with torch.no_grad():
            self.snn.bias.fill_(0.0)
            self.snn.weight.mul_(0.05)

    def forward(self, xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        host_sp = self.host.encode_host_spikes_soft(xb)  # [B, 480]
        w_o, b_o, t_o = self.snn.effective_params()
        aux_logits = F.linear(host_sp, w_o, b_o - t_o)
        sp_out, _, st = self.snn(host_sp.unsqueeze(1))
        sp_out = sp_out.squeeze(1)
        pred = self.decoder(sp_out)
        return sp_out, pred, aux_logits, st


class HybridM100ANN(nn.Module):
    """Абляция для M100: идентичный хост HybridAltAINetV2 + непрерывная float32 MLP-голова (160 -> 12 -> 2)."""

    def __init__(
        self,
        code_in: DeltaOutputCode,
        baseline_mae: np.ndarray,
        window: int = 16,
        f_m: int = 16,
        b_bits: int = 3,
        alpha1: float = 1.2,
    ) -> None:
        super().__init__()
        self.host = HybridAltAINetV2(code=code_in, window=window, f_m=f_m, b_bits=b_bits, alpha1=alpha1)
        in_dim = len(M100_FEATURES) * f_m  # 160
        self.fc1 = nn.Linear(in_dim, 12)
        self.fc2 = nn.Linear(12, len(M100_TARGETS))
        self.register_buffer("out_scale", torch.as_tensor(baseline_mae, dtype=torch.float32).clamp(min=1e-6))
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.05)

    def forward(self, xb: torch.Tensor) -> torch.Tensor:
        a1 = self.host.encode_host_raw(xb)  # [B, 10, 16]
        h = F.gelu(self.fc1(a1.reshape(xb.shape[0], -1)))
        return self.fc2(h) * self.out_scale


class PureM100SNN(nn.Module):
    """Ветка A для M100: TelemetryEncoder (220 входов) -> leaky (40) -> output (12) -> ZeroAnchorSpikeDecoder."""

    def __init__(self, encoder: TelemetryEncoder, code_tgt: DeltaOutputCode) -> None:
        super().__init__()
        n_in = encoder.n_inputs
        n_m = len(encoder.codes)
        n_h = n_m * 4

        in_metric, is_delta, delta_sign = [], [], []
        for j, c in enumerate(encoder.codes):
            nl, nd = len(c.centers), len(c.delta_thresholds)
            in_metric += [j] * c.size
            is_delta += [False] * nl + [True] * (2 * nd)
            delta_sign += [0] * nl + [1] * nd + [-1] * nd
        in_metric_a = np.asarray(in_metric, dtype=np.int32)
        is_delta_a = np.asarray(is_delta, dtype=np.bool_)
        delta_sign_a = np.asarray(delta_sign, dtype=np.int32)

        mask_h = np.zeros((n_h, n_in), dtype=np.bool_)
        h_metric = np.zeros(n_h, dtype=np.int32)
        h_roles = np.zeros(n_h, dtype=np.int32)
        for m in range(n_m):
            own_d = (in_metric_a == m) & is_delta_a
            for r in range(4):
                ih = r * n_m + m
                h_metric[ih] = m
                h_roles[ih] = r
                mask_h[ih] = own_d

        self.leaky = AltAILIFLayer(
            in_features=n_in,
            out_features=n_h,
            threshold=1.0,
            leak_rev=True,
            saturate=True,
            do_not_save=False,
            delay=1,
            connectivity_mask=torch.from_numpy(mask_h),
            quantize_weights=False,
            surrogate_k=2.0,
            learn_threshold=True,
            bias_init=-0.22,
            negative_activation_threshold=16,
            pre_idle_ticks=1,
        )
        self.output = AltAILIFLayer(
            in_features=n_in + n_h,
            out_features=code_tgt.n_outputs,
            threshold=1.0,
            leak_rev=False,
            saturate=True,
            do_not_save=True,
            delay=1,
            connectivity_mask=None,  # 260 <= 512: видит все 10 признаков и 40 нейронов памяти
            quantize_weights=False,
            surrogate_k=2.0,
            bias_init=-1.0,
        )
        self.decoder = ZeroAnchorSpikeDecoder.from_output_code(code_tgt)
        self.register_buffer("decoder_w0", self.decoder.weight.detach().clone())

        with torch.no_grad():
            self.leaky.weight.zero_()
            for idx_h in range(n_h):
                jm, role = int(h_metric[idx_h]), int(h_roles[idx_h])
                up_i = (in_metric_a == jm) & (delta_sign_a == 1)
                dn_i = (in_metric_a == jm) & (delta_sign_a == -1)
                if role in (0, 2):
                    self.leaky.weight[idx_h, up_i] = 0.45
                    self.leaky.weight[idx_h, dn_i] = -0.30
                else:
                    self.leaky.weight[idx_h, dn_i] = 0.45
                    self.leaky.weight[idx_h, up_i] = -0.30
                self.leaky.bias[idx_h] = -0.25 if role < 2 else -0.10
                self.leaky.threshold[idx_h] = 0.85 if role < 2 else 1.45
            self.output.weight.zero_()
            self.output.bias.fill_(0.0)

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        h_sp, _, h_st = self.leaky(x_seq)
        o_in = torch.cat([x_seq, h_sp], dim=-1)
        w_o, b_o, t_o = self.output.effective_params()
        aux_logits = torch.matmul(o_in, w_o.T) + b_o.view(1, 1, -1) - t_o.view(1, 1, -1)
        o_sp, _, o_st = self.output(o_in)
        pred = self.decoder(o_sp)
        h_t = h_st.get("max_abs_tensor")
        o_t = o_st.get("max_abs_tensor")
        if isinstance(h_t, torch.Tensor) and isinstance(o_t, torch.Tensor):
            comb_t = torch.maximum(h_t, o_t)
        elif isinstance(h_t, torch.Tensor):
            comb_t = h_t
        else:
            comb_t = o_t
        stats = {
            "min_potential": min(h_st["min_potential"], o_st["min_potential"]),
            "max_potential": max(h_st["max_potential"], o_st["max_potential"]),
            "within_16bit_potential": bool(h_st["within_16bit_potential"] and o_st["within_16bit_potential"]),
            "max_abs_membrane": max(h_st["max_abs_membrane"], o_st["max_abs_membrane"]),
            "max_abs_tensor": comb_t,
        }
        return o_sp, pred, aux_logits, stats


def run_linear_m100(
    train_segs: list[M100Segment],
    eval_splits: dict[str, list[M100Segment]],
    v_fill: np.ndarray,
    out_dir: Path,
    loss_type: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    window = 16
    x_list, y_list, m_list = [], [], []
    for seg in train_segs:
        has_any = seg.target_valid[:, 0] | seg.target_valid[:, 1]
        valid_t = np.flatnonzero(has_any)
        valid_t = valid_t[valid_t >= window]
        if not valid_t.size:
            continue
        x_win = build_causal_delta_windows(
            seg.values_raw[:, list(M100_TARGET_FEAT_IDX)],
            v_fill[list(M100_TARGET_FEAT_IDX)],
            valid_t,
            window=window,
            obs_mask=seg.obs_mask[:, list(M100_TARGET_FEAT_IDX)],
        )
        x_list.append(x_win)
        y_list.append(seg.target_delta[valid_t])
        m_list.append(seg.target_valid[valid_t])

    x_fit = np.vstack(x_list)
    y_fit = np.vstack(y_list)
    m_fit = np.vstack(m_list)
    weights = np.zeros((2, window), dtype=np.float64)

    for j in range(2):
        mj = m_fit[:, j]
        xf = x_fit[mj, j, :]
        yf = y_fit[mj, j]
        if loss_type == "ols":
            weights[j] = np.linalg.lstsq(xf, yf, rcond=None)[0]
        else:
            # Субсэмплинг до 60k строк для быстрого BFGS L1
            step = max(1, len(xf) // 60_000)
            xf_s, yf_s = xf[::step], yf[::step]
            res = minimize(
                lambda w: float(np.abs(xf_s @ w - yf_s).mean() + 1e-4 * np.sum(w**2)),
                np.zeros(window, dtype=np.float64),
                method="BFGS",
            )
            weights[j] = res.x

    metrics_by_split: dict[str, Any] = {}
    for s_name, segs in eval_splits.items():
        preds = []
        for seg in segs:
            idx = np.arange(len(seg.values_raw), dtype=np.int64)
            xw = build_causal_delta_windows(
                seg.values_raw[:, list(M100_TARGET_FEAT_IDX)],
                v_fill[list(M100_TARGET_FEAT_IDX)],
                idx,
                window=window,
                obs_mask=seg.obs_mask[:, list(M100_TARGET_FEAT_IDX)],
            )
            preds.append(np.einsum("nmw,mw->nm", xw, weights))
        metrics_by_split[s_name] = evaluate_m100_predictions(segs, preds, per_node=(s_name == "test_nodes"))

    run_dir = out_dir / f"linear_16_{loss_type}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "linear_model.npz", weights=weights, v_fill=v_fill)
    res_obj = {
        "model": f"linear_16_{loss_type}",
        "altai_compatible": False,
        "seconds": round(time.perf_counter() - t0, 2),
        "splits": metrics_by_split,
    }
    (run_dir / "summary.json").write_text(json.dumps(res_obj, ensure_ascii=False, indent=2) + "\n")
    print(f"[m100 linear_{loss_type}] val={metrics_by_split['val']['mean_mae_ratio']:.4f} "
          f"test_time={metrics_by_split['test_time']['mean_mae_ratio']:.4f} "
          f"test_nodes={metrics_by_split['test_nodes']['mean_mae_ratio']:.4f}")
    return res_obj


def _eval_m100_continuous_val(
    model: nn.Module,
    val_segs: list[M100Segment],
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        preds = _predict_host_features_in_chunks(
            val_segs, d_mad, v_fill, lambda x_np: model(torch.from_numpy(x_np).to(device)).cpu().numpy()
        )
    return evaluate_m100_predictions(val_segs, preds)["mean_mae_ratio"]


def _train_and_eval_continuous_m100(
    model: nn.Module,
    name: str,
    eval_splits: dict[str, list[M100Segment]],
    v_all_d: torch.Tensor,
    o_all_d: torch.Tensor,
    idx_fit: torch.Tensor,
    y_fit: torch.Tensor,
    m_fit: torch.Tensor,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    mae_crit: NormalizedMAELoss,
    out_dir: Path,
    device: torch.device,
    *,
    stage1_epochs: int = 12,
    stage2_epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 2e-3,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Общий цикл обучения и оценки непрерывных ANN/Seq-моделей на выборке M100."""
    started = time.perf_counter()
    d_mad_t = torch.from_numpy(d_mad).to(device)
    v_fill_t = torch.from_numpy(v_fill).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, stage1_epochs), eta_min=3e-4)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    total_epochs = stage1_epochs + stage2_epochs
    n_fit = len(idx_fit)

    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        stage2 = ep > stage1_epochs
        if ep == stage1_epochs + 1:
            model.load_state_dict(best_state)
            swa_state, swa_count = None, 0
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, stage2_epochs), eta_min=1e-4)

        model.train()
        perm = torch.randperm(n_fit)
        tot_loss = 0.0
        n_b = 0

        for i0 in range(0, n_fit, batch_size):
            bi = perm[i0 : i0 + batch_size]
            xb = _slice_hybrid_batch_torch(v_all_d, o_all_d, idx_fit[bi].to(device), d_mad_t, v_fill_t, augment=True)
            yb = y_fit[bi].to(device)
            mb = m_fit[bi].to(device)

            opt.zero_grad()
            pred = model(xb)
            loss_mae = mae_crit(pred, yb, mb)
            loss_mae.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if (not stage2 and ep >= 2) or stage2:
                swa_state, swa_count = polyak_update(swa_state, model, swa_count)
            tot_loss += float(loss_mae.item())
            n_b += 1

        sched.step()
        val_r = _eval_m100_continuous_val(model, eval_splits["val"], d_mad, v_fill, device)
        improved = val_r < best_val
        if improved:
            best_val = val_r
            best_state = copy.deepcopy(model.state_dict())

        if swa_state is not None and swa_count >= 10:
            cur_copy = copy.deepcopy(model.state_dict())
            model.load_state_dict(swa_state)
            val_swa = _eval_m100_continuous_val(model, eval_splits["val"], d_mad, v_fill, device)
            if val_swa < best_val:
                best_val = val_swa
                best_state = copy.deepcopy(swa_state)
                improved = True
            model.load_state_dict(cur_copy)

        print(f"[m100 {name}] ep {ep:2d} (s{2 if stage2 else 1}): loss={tot_loss/max(n_b,1):.4f} "
              f"val={val_r:.4f} {'*' if improved else ''} ({time.perf_counter()-t0:.2f}s)")

    model.load_state_dict(best_state)
    model.eval()

    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_split: dict[str, Any] = {}
    with torch.no_grad():
        for s_name, segs in eval_splits.items():
            preds = _predict_host_features_in_chunks(
                segs, d_mad, v_fill, lambda x_np: model(torch.from_numpy(x_np).to(device)).cpu().numpy()
            )
            metrics_by_split[s_name] = evaluate_m100_predictions(segs, preds, per_node=(s_name == "test_nodes"))

    model.cpu()
    res_obj: dict[str, Any] = {
        "model": name,
        "altai_compatible": False,
        "altai_audit": None,
        "param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seconds": round(time.perf_counter() - started, 2),
        "splits": metrics_by_split,
    }
    if extra_meta:
        res_obj.update(extra_meta)
    (run_dir / "summary.json").write_text(json.dumps(res_obj, ensure_ascii=False, indent=2) + "\n")
    print(f"[m100 {name}] val={metrics_by_split['val']['mean_mae_ratio']:.4f} "
          f"test_time={metrics_by_split['test_time']['mean_mae_ratio']:.4f} "
          f"test_nodes={metrics_by_split['test_nodes']['mean_mae_ratio']:.4f}")
    return res_obj


def run_sequence_m100(
    train_segs: list[M100Segment],
    eval_splits: dict[str, list[M100Segment]],
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    baseline_mae: np.ndarray,
    out_dir: Path,
    device: torch.device,
    *,
    arch: str,
    d_model: int = 48,
    num_layers: int = 2,
    nhead: int = 4,
    d_ctx: int = 24,
    emb_dim: int = 16,
    dropout: float = 0.10,
    stage1_epochs: int = 12,
    stage2_epochs: int = 8,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Обучает и оценивает GRU/LSTM/Transformer на выборке M100."""
    v_all, o_all, idx_fit, y_fit, m_fit = _build_window_store(train_segs, window=16)
    v_all_d = v_all.to(device)
    o_all_d = o_all.to(device)
    mae_crit = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)

    model = build_seq_model_for_dataset(
        arch=arch,
        n_metrics=len(M100_FEATURES),
        out_scale=baseline_mae,
        target_indices=M100_TARGET_FEAT_IDX,
        window=16,
        d_model=d_model,
        num_layers=num_layers,
        nhead=nhead,
        d_ctx=d_ctx,
        emb_dim=emb_dim,
        dropout=dropout,
    ).to(device)
    return _train_and_eval_continuous_m100(
        model,
        f"{arch}_m100",
        eval_splits,
        v_all_d,
        o_all_d,
        idx_fit,
        y_fit,
        m_fit,
        d_mad,
        v_fill,
        mae_crit,
        out_dir,
        device,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        batch_size=batch_size,
        extra_meta={"seq_arch": arch, "d_model": d_model, "num_layers": num_layers, "nhead": nhead, "d_ctx": d_ctx},
    )


def run_hybrid_m100(
    train_segs: list[M100Segment],
    eval_splits: dict[str, list[M100Segment]],
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    baseline_mae: np.ndarray,
    code_in: DeltaOutputCode,
    code_tgt: DeltaOutputCode,
    out_dir: Path,
    device: torch.device,
    *,
    is_snn: bool,
    stage1_epochs: int = 12,
    stage2_epochs: int = 8,
    batch_size: int = 1024,
    knp_backend: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    v_all, o_all, idx_fit, y_fit, m_fit = _build_window_store(train_segs, window=16)
    v_all_d = v_all.to(device)
    o_all_d = o_all.to(device)
    d_mad_t = torch.from_numpy(d_mad).to(device)
    v_fill_t = torch.from_numpy(v_fill).to(device)
    mae_crit = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)

    if not is_snn:
        model = HybridM100ANN(code_in, baseline_mae, window=16, f_m=16, b_bits=3, alpha1=1.2).to(device)
        return _train_and_eval_continuous_m100(
            model,
            "hybrid_ann_m100",
            eval_splits,
            v_all_d,
            o_all_d,
            idx_fit,
            y_fit,
            m_fit,
            d_mad,
            v_fill,
            mae_crit,
            out_dir,
            device,
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
            batch_size=batch_size,
        )

    yt_fit = torch.from_numpy(code_tgt.targets(y_fit.numpy()).astype(np.float32))
    pos_c = yt_fit.sum(dim=0)
    neg_c = float(yt_fit.shape[0]) - pos_c
    c_pos = torch.clamp((neg_c / pos_c.clamp(min=1.0)) ** 0.20, 1.0, 4.0).view(1, -1).to(device)
    model: nn.Module = HybridM100SNN(code_in, code_tgt, window=16, f_m=16, b_bits=3, alpha1=1.2).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, stage1_epochs), eta_min=3e-4)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    row_scale: torch.Tensor | None = None

    @torch.no_grad()
    def _eval_val(quantized: bool) -> float:
        model.eval()
        if is_snn:
            assert isinstance(model, HybridM100SNN)
            prev_q = model.snn.quantize_weights
            model.snn.quantize_weights = quantized
            def _fn(x_np: np.ndarray) -> np.ndarray:
                xt = torch.from_numpy(x_np).to(device)
                hsp = model.host.encode_host_spikes_soft(xt)
                sp, _, _ = model.snn(hsp.unsqueeze(1))
                return model.decoder(sp.squeeze(1)).cpu().numpy()
            preds = _predict_host_features_in_chunks(eval_splits["val"], d_mad, v_fill, _fn)
            model.snn.quantize_weights = prev_q
        else:
            def _fn(x_np: np.ndarray) -> np.ndarray:
                return model(torch.from_numpy(x_np).to(device)).cpu().numpy()
            preds = _predict_host_features_in_chunks(eval_splits["val"], d_mad, v_fill, _fn)
        return evaluate_m100_predictions(eval_splits["val"], preds)["mean_mae_ratio"]

    total_epochs = stage1_epochs + stage2_epochs
    n_fit = len(idx_fit)

    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        if ep == stage1_epochs + 1:
            model.load_state_dict(best_state)
            swa_state, swa_count = None, 0
            if is_snn:
                assert isinstance(model, HybridM100SNN)
                model.snn.quantize_weights = False
                with torch.no_grad():
                    pre_eb = (model.snn.bias - model.snn.threshold).detach().clone()
                    model.snn.calibrate_to_integer_scale(weight_cap=64.0)
                    post_eb = (model.snn.bias - model.snn.threshold).detach().clone()
                    row_scale = ((-post_eb) / (-pre_eb).clamp(min=0.05)).clamp(min=1.0).view(1, -1)
                model.snn.quantize_weights = True
                model.snn.surrogate_k = 0.025
                model.snn.bias.data.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
                model.snn.weight.data.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
                best_val = _eval_val(quantized=True)
                best_state = copy.deepcopy(model.state_dict())
                opt = torch.optim.AdamW(
                    [
                        {"params": list(model.host.parameters()) + list(model.decoder.parameters()), "lr": 3e-4, "weight_decay": 1e-3},
                        {"params": list(model.snn.parameters()), "lr": 0.02, "weight_decay": 1e-4},
                    ]
                )
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, stage2_epochs), eta_min=1e-4)

        is_qat = ep > stage1_epochs
        model.train()
        perm = torch.randperm(n_fit)
        tot_loss = 0.0
        n_b = 0

        for i0 in range(0, n_fit, batch_size):
            bi = perm[i0 : i0 + batch_size]
            xb = _slice_hybrid_batch_torch(v_all_d, o_all_d, idx_fit[bi].to(device), d_mad_t, v_fill_t, augment=True)
            yb = y_fit[bi].to(device)
            mb = m_fit[bi].to(device)

            opt.zero_grad()
            if is_snn:
                assert isinstance(model, HybridM100SNN)
                yt = yt_fit[bi].to(device)
                _, pred, aux_l, st = model(xb)
                log_n = aux_l / row_scale if (is_qat and row_scale is not None) else aux_l
                sp_soft = torch.sigmoid(8.0 * log_n)
                pred_soft = model.decoder(sp_soft)
                loss_mae = mae_crit(pred_soft, yb, mb) + (0.35 if is_qat else 0.30) * mae_crit(pred, yb, mb)
                sgn = 2.0 * yt - 1.0
                mw = torch.where(yt > 0.5, c_pos, 1.0)
                t_mask = torch.cat([mb[:, 0:1].expand(-1, 6), mb[:, 1:2].expand(-1, 6)], dim=1).to(torch.float32)
                loss_m = (0.12 if is_qat else 0.15) * (mw * F.relu(0.15 - sgn * log_n) * t_mask).mean()
                safe_lim = 24000.0 if is_qat else 12.0
                loss = loss_mae + loss_m + 0.02 * potential_range_loss(st, safe_limit=safe_lim)
                if is_qat:
                    loss = loss + 2e-3 * F.mse_loss(model.decoder.weight, model.decoder_w0)
            else:
                pred = model(xb)
                loss_mae = mae_crit(pred, yb, mb)
                loss = loss_mae

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if is_snn and is_qat:
                assert isinstance(model, HybridM100SNN)
                with torch.no_grad():
                    model.snn.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
                    model.snn.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
            if (not is_qat and ep >= 2) or is_qat:
                swa_state, swa_count = polyak_update(swa_state, model, swa_count)
            tot_loss += float(loss_mae.item())
            n_b += 1

        sched.step()
        val_r = _eval_val(quantized=is_qat)
        improved = val_r < best_val
        if improved:
            best_val = val_r
            best_state = copy.deepcopy(model.state_dict())

        if swa_state is not None and swa_count >= 10:
            cur_copy = copy.deepcopy(model.state_dict())
            model.load_state_dict(swa_state)
            val_swa = _eval_val(quantized=is_qat)
            if val_swa < best_val:
                best_val = val_swa
                best_state = copy.deepcopy(swa_state)
                improved = True
            model.load_state_dict(cur_copy)

        tag = "hybrid_snn" if is_snn else "hybrid_ann"
        print(f"[m100 {tag}] ep {ep:2d} (s{2 if is_qat else 1}): loss={tot_loss/max(n_b,1):.4f} "
              f"val={val_r:.4f} {'*' if improved else ''} ({time.perf_counter()-t0:.2f}s)")

    model.load_state_dict(best_state)
    model.eval()
    model.cpu()

    name = "hybrid_altai_m100" if is_snn else "hybrid_ann_m100"
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_by_split: dict[str, Any] = {}
    audit: dict[str, Any] | None = None
    knp_seconds_total = 0.0

    if is_snn:
        assert isinstance(model, HybridM100SNN)
        model.snn.quantize_weights = True
        spec = export_to_altai_spec(n_inputs=480, output_layer=model.snn)
        audit = ah.audit_altai_network(spec)
        assert audit["within_8bit_weights"] and audit["within_4_unique_weights"] and audit["fits_prototype_16_cores"]
        ah.save_altai_spec(spec, run_dir / "altai_spec.npz")
        dec_w = model.decoder.export_weights()

        # Прогоняем все сплиты через реальный KNP SingleThreadedCPUBackend (если передан) или NumPy-симулятор
        min_pot, max_pot = 0, 0
        knp_mismatches: int | None = None
        for s_name, segs in eval_splits.items():
            host_sp_segs = _predict_host_features_in_chunks(
                segs, d_mad, v_fill, lambda x_np: model.host.encode_host_binary(torch.from_numpy(x_np))
            )
            knp_sp_segs, knp_s, knp_mism = verify_knp_segments(
                spec, host_sp_segs, f"{name}_{s_name}", knp_backend=knp_backend
            )
            if knp_mism is not None:
                knp_mismatches = (knp_mismatches or 0) + knp_mism
            knp_seconds_total += knp_s
            for h_sp in host_sp_segs:
                _, st_np = ah.simulate_altai_network(spec, h_sp)
                min_pot = min(min_pot, int(st_np["min_potential"]))
                max_pot = max(max_pot, int(st_np["max_potential"]))
            preds = [decode_with_learned_weights(sp, code_tgt, dec_w) for sp in knp_sp_segs]
            metrics_by_split[s_name] = evaluate_m100_predictions(segs, preds, per_node=(s_name == "test_nodes"))

        audit["min_potential"] = min_pot
        audit["max_potential"] = max_pot
        audit["within_16bit_potential"] = (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX)
        audit["knp_vs_numpy_mismatched_spikes"] = knp_mismatches
        audit["knp_seconds_total"] = round(knp_seconds_total, 2)
    else:
        for s_name, segs in eval_splits.items():
            preds = _predict_host_features_in_chunks(
                segs, d_mad, v_fill, lambda x_np: model(torch.from_numpy(x_np)).detach().numpy()
            )
            metrics_by_split[s_name] = evaluate_m100_predictions(segs, preds, per_node=(s_name == "test_nodes"))

    res_obj = {
        "model": name,
        "altai_compatible": bool(is_snn),
        "altai_audit": audit,
        "seconds": round(time.perf_counter() - started, 2),
        "splits": metrics_by_split,
    }
    (run_dir / "summary.json").write_text(json.dumps(res_obj, ensure_ascii=False, indent=2) + "\n")
    print(f"[m100 {name}] val={metrics_by_split['val']['mean_mae_ratio']:.4f} "
          f"test_time={metrics_by_split['test_time']['mean_mae_ratio']:.4f} "
          f"test_nodes={metrics_by_split['test_nodes']['mean_mae_ratio']:.4f}")
    return res_obj


def run_pure_m100(
    train_segs: list[M100Segment],
    eval_splits: dict[str, list[M100Segment]],
    baseline_mae: np.ndarray,
    out_dir: Path,
    device: torch.device,
    knp_backend: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    # Фитируем TelemetryEncoder на всех 10 признаках train
    enc_segs = [{m: seg.values_raw[:, j] for j, m in enumerate(M100_FEATURES)} for seg in train_segs]
    encoder = TelemetryEncoder.fit(enc_segs, M100_FEATURES, n_level_neurons=16)

    tgt_thresholds = [
        sorted(set(c.delta_thresholds)) for c in encoder.codes if c.name in M100_TARGETS
    ]
    code_tgt = DeltaOutputCode(M100_TARGETS, tgt_thresholds)
    all_fit_d = np.vstack([s.target_delta[s.target_valid[:, 0] & s.target_valid[:, 1]] for s in train_segs])
    code_tgt.fit_values(all_fit_d)

    train_sp_segs = [encode_m100_telemetry_fast(encoder, seg) for seg in train_segs]
    model = PureM100SNN(encoder, code_tgt).to(device)
    mae_crit = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)

    # Формируем BPTT-чанки (T=64, stride=24 -> ~15k чанков -> 150 батчей/эпоху)
    chunk_len = 64
    chunks_x, chunks_y, chunks_m, chunks_yt = [], [], [], []
    for seg, sp in zip(train_segs, train_sp_segs):
        yt_seg = code_tgt.targets(seg.target_delta).astype(np.float32)
        for s0 in range(0, len(sp) - chunk_len + 1, 24):
            m_sub = seg.target_valid[s0 : s0 + chunk_len]
            if not m_sub.any():
                continue
            chunks_x.append(sp[s0 : s0 + chunk_len])
            chunks_y.append(seg.target_delta[s0 : s0 + chunk_len])
            chunks_m.append(m_sub)
            chunks_yt.append(yt_seg[s0 : s0 + chunk_len])

    x_tr = torch.from_numpy(np.stack(chunks_x).astype(np.float32))
    y_tr = torch.from_numpy(np.stack(chunks_y).astype(np.float32))
    m_tr = torch.from_numpy(np.stack(chunks_m).astype(np.bool_))
    yt_tr = torch.from_numpy(np.stack(chunks_yt).astype(np.float32))

    pos_c = yt_tr.sum(dim=(0, 1))
    neg_c = float(yt_tr.shape[0] * yt_tr.shape[1]) - pos_c
    c_pos = torch.clamp((neg_c / pos_c.clamp(min=1.0)) ** 0.20, 1.0, 4.0).view(1, 1, -1).to(device)

    val_sp_segs = [encode_m100_telemetry_fast(encoder, seg) for seg in eval_splits["val"]]

    @torch.no_grad()
    def _eval_val_pure(quantized: bool) -> float:
        model.eval()
        pl, po = model.leaky.quantize_weights, model.output.quantize_weights
        model.leaky.quantize_weights = quantized
        model.output.quantize_weights = quantized
        # Группируем сегменты val одинаковой длины в один батч (ускоряет прогон по времени в ~14x)
        by_len: dict[int, list[int]] = {}
        for i_s, sp_np in enumerate(val_sp_segs):
            by_len.setdefault(len(sp_np), []).append(i_s)
        preds: list[np.ndarray | None] = [None] * len(val_sp_segs)
        for _l, idxs in by_len.items():
            xb_val = torch.from_numpy(np.stack([val_sp_segs[i] for i in idxs]).astype(np.float32)).to(device)
            _, pr, _, _ = model(xb_val)
            pr_np = pr.cpu().numpy()
            for k_b, orig_i in enumerate(idxs):
                preds[orig_i] = pr_np[k_b]
        model.leaky.quantize_weights = pl
        model.output.quantize_weights = po
        return evaluate_m100_predictions(eval_splits["val"], [p for p in preds if p is not None])["mean_mae_ratio"]

    opt = torch.optim.AdamW(
        [
            {"params": list(model.leaky.parameters()), "lr": 2.5e-3, "weight_decay": 1e-3},
            {"params": list(model.output.parameters()), "lr": 5e-3, "weight_decay": 5e-4},
            {"params": list(model.decoder.parameters()), "lr": 2e-4, "weight_decay": 1e-4},
        ]
    )
    stage1_epochs, stage2_epochs = 8, 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage1_epochs, eta_min=5e-4)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    row_scale: torch.Tensor | None = None

    n_chunks = len(x_tr)
    batch_size = 128
    for ep in range(1, stage1_epochs + stage2_epochs + 1):
        t0 = time.perf_counter()
        if ep == stage1_epochs + 1:
            model.load_state_dict(best_state)
            model.leaky.quantize_weights = False
            model.output.quantize_weights = False
            with torch.no_grad():
                pre_eb = (model.output.bias - model.output.threshold).detach().clone()
                model.leaky.calibrate_to_integer_scale(weight_cap=36.0, preserve_threshold=True)
                model.output.calibrate_to_integer_scale(weight_cap=64.0)
                post_eb = (model.output.bias - model.output.threshold).detach().clone()
                row_scale = ((-post_eb) / (-pre_eb).clamp(min=0.05)).clamp(min=1.0).view(1, 1, -1)
            model.leaky.quantize_weights = True
            model.output.quantize_weights = True
            model.leaky.surrogate_k = 0.025
            model.output.surrogate_k = 0.025
            with torch.no_grad():
                model.leaky.bias.clamp_(ah.ALTAI_BIAS_MIN, -1.0)
                model.output.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
            best_val = _eval_val_pure(quantized=True)
            best_state = copy.deepcopy(model.state_dict())
            opt = torch.optim.AdamW(
                [
                    {"params": list(model.leaky.parameters()), "lr": 0.004, "weight_decay": 1e-4},
                    {"params": list(model.output.parameters()), "lr": 0.02, "weight_decay": 1e-4},
                    {"params": list(model.decoder.parameters()), "lr": 2e-4, "weight_decay": 1e-4},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage2_epochs, eta_min=0.002)

        is_qat = ep > stage1_epochs
        model.train()
        perm = torch.randperm(n_chunks)
        tot_l = 0.0
        n_b = 0
        for i0 in range(0, n_chunks, batch_size):
            bi = perm[i0 : i0 + batch_size]
            xb = x_tr[bi].to(device)
            yb = y_tr[bi].to(device)
            mb = m_tr[bi].to(device)
            yt = yt_tr[bi].to(device)

            opt.zero_grad()
            _, pred, aux_l, st = model(xb)
            log_n = aux_l / row_scale if (is_qat and row_scale is not None) else aux_l
            pred_soft = model.decoder(torch.sigmoid(8.0 * log_n))
            loss_mae = mae_crit(pred_soft, yb, mb) + (0.35 if is_qat else 0.25) * mae_crit(pred, yb, mb)
            sgn = 2.0 * yt - 1.0
            mw = torch.where(yt > 0.5, c_pos, 1.0)
            t_mask = torch.cat([mb[:, :, 0:1].expand(-1, -1, 6), mb[:, :, 1:2].expand(-1, -1, 6)], dim=-1).to(torch.float32)
            loss_m = (0.15 if is_qat else 0.20) * (mw * F.relu(0.15 - sgn * log_n) * t_mask).mean()
            safe_lim = 24000.0 if is_qat else 12.0
            loss = loss_mae + loss_m + 0.02 * potential_range_loss(st, safe_limit=safe_lim) + 2e-3 * F.mse_loss(model.decoder.weight, model.decoder_w0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                if is_qat:
                    model.leaky.bias.clamp_(ah.ALTAI_BIAS_MIN, -1.0)
                    model.leaky.threshold.clamp_(1.0, 65535.0)
                    model.leaky.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
                    model.output.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
                    model.output.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
                else:
                    model.leaky.bias.clamp_(-2.0, -0.05)
                    model.leaky.threshold.clamp_(0.4, 8.0)
            tot_l += float(loss_mae.item())
            n_b += 1

        sched.step()
        val_r = _eval_val_pure(quantized=is_qat)
        improved = val_r < best_val
        if improved:
            best_val = val_r
            best_state = copy.deepcopy(model.state_dict())
        print(f"[m100 pure_altai] ep {ep:2d} (s{2 if is_qat else 1}): loss={tot_l/max(n_b,1):.4f} "
              f"val={val_r:.4f} {'*' if improved else ''} ({time.perf_counter()-t0:.2f}s)")

    model.load_state_dict(best_state)
    model.eval()
    model.cpu()
    model.leaky.quantize_weights = True
    model.output.quantize_weights = True
    spec = export_to_altai_spec(n_inputs=encoder.n_inputs, output_layer=model.output, hidden_layer=model.leaky)
    audit = ah.audit_altai_network(spec)
    assert audit["within_8bit_weights"] and audit["within_4_unique_weights"] and audit["fits_prototype_16_cores"]

    run_dir = out_dir / "pure_altai_m100"
    run_dir.mkdir(parents=True, exist_ok=True)
    ah.save_altai_spec(spec, run_dir / "altai_spec.npz")
    dec_w = model.decoder.export_weights()

    metrics_by_split: dict[str, Any] = {}
    min_pot, max_pot = 0, 0
    knp_seconds_total = 0.0
    knp_mismatches: int | None = None
    for s_name, segs in eval_splits.items():
        sp_segs = val_sp_segs if s_name == "val" else [encode_m100_telemetry_fast(encoder, seg) for seg in segs]
        knp_sp_segs, knp_s, knp_mism = verify_knp_segments(
            spec, sp_segs, f"pure_m100_{s_name}", knp_backend=knp_backend
        )
        if knp_mism is not None:
            knp_mismatches = (knp_mismatches or 0) + knp_mism
        knp_seconds_total += knp_s
        for sp_in in sp_segs:
            _, st_np = ah.simulate_altai_network(spec, sp_in)
            min_pot = min(min_pot, int(st_np["min_potential"]))
            max_pot = max(max_pot, int(st_np["max_potential"]))
        preds = [decode_with_learned_weights(sp, code_tgt, dec_w) for sp in knp_sp_segs]
        metrics_by_split[s_name] = evaluate_m100_predictions(segs, preds, per_node=(s_name == "test_nodes"))

    audit["min_potential"] = min_pot
    audit["max_potential"] = max_pot
    audit["within_16bit_potential"] = (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX)
    audit["knp_vs_numpy_mismatched_spikes"] = knp_mismatches
    audit["knp_seconds_total"] = round(knp_seconds_total, 2)

    res_obj = {
        "model": "pure_altai_m100",
        "altai_compatible": True,
        "altai_audit": audit,
        "seconds": round(time.perf_counter() - started, 2),
        "splits": metrics_by_split,
    }
    (run_dir / "summary.json").write_text(json.dumps(res_obj, ensure_ascii=False, indent=2) + "\n")
    print(f"[m100 pure_altai_m100] val={metrics_by_split['val']['mean_mae_ratio']:.4f} "
          f"test_time={metrics_by_split['test_time']['mean_mae_ratio']:.4f} "
          f"test_nodes={metrics_by_split['test_nodes']['mean_mae_ratio']:.4f}")
    return res_obj


def write_m100_markdown_summary(results: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        "# Тестирование архитектур knp_forecast на выборке M100 (апрель 2022)\n",
        "- `train`: 1–18 апреля (14 узлов), `val`: 19–22 апреля (14 узлов)",
        "- `test_time`: 23–30 апреля (14 узлов, будущее время)",
        "- `test_nodes`: 23–30 апреля (4 отложенных узла `m100-30`, `m100-338`, `m100-796` без GPU, `m100-864`)\n",
        "## 1. Сводные результаты по сплитам\n",
        "| Модель | Совм. с Алтай-2 | Сплит | CPU MAE (°C) | CPU MAE/MAE₀ | GPU MAE (°C) | GPU MAE/MAE₀ | Сред. MAE/MAE₀ |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        comp = "Да" if r["altai_compatible"] else "Нет"
        for sp in ("val", "test_time", "test_nodes"):
            s = r["splits"][sp]
            c, g = s["cpu_temp_c"], s["gpu_temp_c"]
            lines.append(
                f"| `{r['model']}` | {comp} | {sp} | {c['mae']:.4f} | {c['mae_ratio']:.4f} | "
                f"{g['mae']:.4f} | {g['mae_ratio']:.4f} | **{s['mean_mae_ratio']:.4f}** |"
            )

    lines.append("\n## 2. Поузловая проверка на отложенных узлах `test_nodes` (включая `m100-796` без GPU)\n")
    lines.append("| Модель | Узел | CPU пары | CPU MAE/MAE₀ | GPU пары | GPU MAE/MAE₀ |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in results:
        pn = r["splits"]["test_nodes"].get("per_node", {})
        for dev in sorted(pn):
            c = pn[dev]["cpu_temp_c"]
            g = pn[dev]["gpu_temp_c"]
            g_str = f"{g['mae_ratio']:.4f}" if g["mae_ratio"] is not None else "— (нет GPU)"
            lines.append(
                f"| `{r['model']}` | `{dev}` | {c['pairs']} | {c['mae_ratio']:.4f} | {g['pairs']} | {g_str} |"
            )

    lines.append("\n## 3. Аппаратный аудит «Алтай-2» и верификация в KNP 2.0\n")
    lines.append("| Модель | Нейроны | Синапсы | Уник. `|w|` | Потенциал int16 | Ядер (упак.) | Расх. спайков KNP |")
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for r in results:
        a = r.get("altai_audit")
        if not a:
            continue
        mism_s = "—" if a["knp_vs_numpy_mismatched_spikes"] is None else str(a["knp_vs_numpy_mismatched_spikes"])
        lines.append(
            f"| `{r['model']}` | {a['total_neurons']} | {a['total_synapses']} | "
            f"{a['min_unique_weights_per_neuron']}/{a['max_unique_weights_per_neuron']} | "
            f"[{a['min_potential']}..{a['max_potential']}] | {a['cores_packed']} | {mism_s} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/m100_apr2022"))
    parser.add_argument("--output", type=Path, default=Path("runs/m100_benchmark"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--only-seq", action="store_true", help="Обучить только GRU/LSTM/Transformer и объединить с существующими summary.json")
    parser.add_argument("--knp-backend", type=Path, default=None, help="Путь к libknp-cpu-single-threaded-backend.so для сверки с KNP")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    args.output.mkdir(parents=True, exist_ok=True)
    train_segs, v_fill = load_m100_segments(args.data / "train.parquet", v_fill=None)
    val_segs, _ = load_m100_segments(args.data / "val.parquet", v_fill=v_fill)
    test_time_segs, _ = load_m100_segments(args.data / "test_time.parquet", v_fill=v_fill)
    test_nodes_segs, _ = load_m100_segments(args.data / "test_nodes.parquet", v_fill=v_fill)

    d_mad, baseline_mae = compute_m100_stats(train_segs)
    print(f"Loaded M100: train={len(train_segs)} segs, val={len(val_segs)}, test_time={len(test_time_segs)}, test_nodes={len(test_nodes_segs)}")
    print(f"Train target baseline MAE0 (CPU, GPU): {baseline_mae.tolist()}")

    eval_splits = {"val": val_segs, "test_time": test_time_segs, "test_nodes": test_nodes_segs}

    results: list[dict[str, Any]] = []
    base_names = ("linear_16_ols", "linear_16_l1", "pure_altai_m100", "hybrid_altai_m100", "hybrid_ann_m100")
    if args.only_seq:
        for bn in base_names:
            sp = args.output / bn / "summary.json"
            if sp.exists():
                results.append(json.loads(sp.read_text(encoding="utf-8")))
            else:
                print(f"[warn] не найден базовый {sp}, пропускаю при --only-seq")
    else:
        # Готовим энкодер и коды для гибридных/спайковых моделей
        enc_segs = [{m: seg.values_raw[:, j] for j, m in enumerate(M100_FEATURES)} for seg in train_segs]
        encoder = TelemetryEncoder.fit(enc_segs, M100_FEATURES, n_level_neurons=16)
        code_in = DeltaOutputCode.from_encoder(encoder)
        tgt_thresholds = [sorted(set(c.delta_thresholds)) for c in encoder.codes if c.name in M100_TARGETS]
        code_tgt = DeltaOutputCode(M100_TARGETS, tgt_thresholds)
        all_fit_d = np.vstack([s.target_delta[s.target_valid[:, 0] & s.target_valid[:, 1]] for s in train_segs])
        code_tgt.fit_values(all_fit_d)

        results.extend([
            run_linear_m100(train_segs, eval_splits, v_fill, args.output, "ols"),
            run_linear_m100(train_segs, eval_splits, v_fill, args.output, "l1"),
            run_pure_m100(train_segs, eval_splits, baseline_mae, args.output, device, knp_backend=args.knp_backend),
            run_hybrid_m100(
                train_segs, eval_splits, d_mad, v_fill, baseline_mae, code_in, code_tgt, args.output, device, is_snn=True, knp_backend=args.knp_backend
            ),
            run_hybrid_m100(
                train_segs, eval_splits, d_mad, v_fill, baseline_mae, code_in, code_tgt, args.output, device, is_snn=False
            ),
        ])

    for arch in ("gru", "lstm", "transformer"):
        results.append(
            run_sequence_m100(
                train_segs, eval_splits, d_mad, v_fill, baseline_mae, args.output, device, arch=arch
            )
        )

    (args.output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    write_m100_markdown_summary(results, args.output)
    print(f"Полный бенчмарк M100 сохранён в {args.output / 'summary.md'}")


if __name__ == "__main__":
    main()
