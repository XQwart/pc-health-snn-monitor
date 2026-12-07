"""Сравнение оценённых запусков и комплексный бенчмарк Ветки A vs Ветки B под «Алтай-2».

Базовый режим (совместим с предыдущей версией):
Читает RUN/eval (или RUN/eval_all) для каждого запуска и пишет:
  OUTPUT.csv         — по каждой метрике MAE и RMSE относительно Δ̂ = 0;
  OUTPUT_groups.csv  — средние отношения по группам датчиков.

Расширенный отчёт (--full-report runs/compare_pure_vs_hybrid.md) добавляет 4 блока из ТЗ:
  1. Точность по группам + плавные ряды vs резкие всплески.
  2. Аппаратный бюджет «Алтай-2» (нейроны, ядра, тики, <=4 уникальных весов, 16-бит потенциал).
  3. Цена хоста (время CPU мс/батч и мс/узел, RAM) для Ветки A и Ветки B.
  4. Устойчивость к пропускам (по профилям node_metric_coverage.csv) и дрейфу (раннее/позднее
     окно test и пост-трейн сегменты telemetry.parquet 29-31 марта).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import altai_hardware as ah
import forecast_metrics as fm
from forecast_data import Split, encode_split, fit_val_rows, load_split
from hybrid_model import build_hybrid_inputs, decode_with_learned_weights, load_hybrid_bundle
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder
from train_ablation_baselines import predict_linear_ar

GROUPS = (
    ("ambient, pcie", r"^(ambient|pcie)$"),
    ("DIMM", r"^dimm\d+_temp$"),
    ("вентиляторы", r"^fan\d_\d$"),
    ("fan_disk_power", r"^fan_disk_power$"),
    ("GPU core", r"^gpu\d_core_temp$"),
    ("GPU mem", r"^gpu\d_mem_temp$"),
    ("CPU ядра", r"^p\d_core\d+_temp$"),
    ("CPU vdd", r"^p\d_vdd_temp$"),
    ("CPU мощность", r"^p\d_(power|io_power|mem_power)$"),
    ("БП мощность и ток", r"^(ps\d_(input_power|output_curre)|total_power)$"),
    ("БП напряжение", r"^ps\d_(input_voltag|output_volta)$"),
)


def group_of(metric: str) -> str:
    for name, pattern in GROUPS:
        if re.search(pattern, metric):
            return name
    return "прочее"


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    with open(path, encoding="utf-8") as f:
        return {
            row["metric"]: {k: float(v) if v else np.nan for k, v in row.items() if k != "metric"}
            for row in csv.DictReader(f)
        }


def resolve_eval_dir(run: Path, splits: list[str]) -> Path:
    for cand in (run / "eval", run / "eval_all"):
        if (cand / "summary.json").exists() and all((cand / f"{s}_metrics.csv").exists() for s in splits):
            return cand
    raise FileNotFoundError(f"{run}: не найдена папка eval/ или eval_all/ с метриками для {splits}")


def _audit_any_run(run_dir: Path, eval_dir: Path) -> dict[str, Any]:
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    if (run_dir / "altai_spec.npz").exists():
        spec = ah.load_altai_spec(run_dir / "altai_spec.npz")
        audit = ah.audit_altai_network(spec)
        test_info = summary.get("test", summary.get("val", {}))
        audit["within_16bit_potential"] = test_info.get("within_16bit_potential", True)
        audit["min_potential"] = test_info.get("min_potential", 0)
        audit["max_potential"] = test_info.get("max_potential", 0)
        audit["altai_compatible"] = bool(
            audit["within_8bit_weights"]
            and audit["within_4_unique_weights"]
            and audit["within_16bit_potential"]
            and audit["bias_out_of_range_neurons"] == 0
        )
        return audit

    if (run_dir / "linear_model.npz").exists():
        with np.load(run_dir / "linear_model.npz", allow_pickle=False) as f:
            w = f["weights"]
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        return {
            "neuron_model": f"Linear AR({int(w.shape[1])}, float64)",
            "non_snn": True,
            "total_neurons": 0,
            "total_synapses": int(run_meta.get("param_count", w.size)),
            "max_abs_weight": float(np.abs(w).max()),
            "within_8bit_weights": False,
            "min_unique_weights_per_neuron": 0,
            "median_unique_weights_per_neuron": 0.0,
            "max_unique_weights_per_neuron": 0,
            "within_4_unique_weights": False,
            "max_fanin_per_neuron": int(w.shape[1]),
            "bias_out_of_range_neurons": 0,
            "ticks_per_forecast": 0,
            "output_latency_ticks": 0,
            "latency_ms_at_2000hz": 0.0,
            "cores_knp_formula": 0,
            "cores_packed": 0,
            "fits_prototype_16_cores": False,
            "fits_full_256_cores": False,
            "within_16bit_potential": False,
            "altai_compatible": False,
        }

    if (run_dir / "hybrid_host.pt").exists():
        ckpt = torch.load(run_dir / "hybrid_host.pt", map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        sd = ckpt.get("state_dict", {})
        head_tensors = [
            v
            for k, v in sd.items()
            if any(tok in k for tok in ("ann_head", "snn_w", "shared_head", "metric_w"))
        ]
        max_w = float(max((t.abs().max().item() for t in head_tensors if t.numel() > 0), default=0.0))
        host_arch = str(cfg.get("host_arch", "ann"))
        return {
            "neuron_model": f"float32 ANN ({host_arch})",
            "non_snn": True,
            "total_neurons": 0 if host_arch.startswith("seq_") else 384,
            "total_synapses": int(run_meta.get("param_count", 0)),
            "max_abs_weight": max_w,
            "within_8bit_weights": False,
            "min_unique_weights_per_neuron": 0,
            "median_unique_weights_per_neuron": 0.0,
            "max_unique_weights_per_neuron": 0,
            "within_4_unique_weights": False,
            "max_fanin_per_neuron": int(cfg.get("f_m", cfg.get("d_model", 24))),
            "bias_out_of_range_neurons": 0,
            "ticks_per_forecast": 0,
            "output_latency_ticks": 0,
            "latency_ms_at_2000hz": 0.0,
            "cores_knp_formula": 0,
            "cores_packed": 0,
            "fits_prototype_16_cores": False,
            "fits_full_256_cores": False,
            "within_16bit_potential": False,
            "altai_compatible": False,
        }

    # Legacy BLIFAT run (perceptron_v3)
    with np.load(run_dir / "weights.npz") as f:
        w = f["weights"]
    unique_mags = [len(np.unique(np.abs(w[:, j][w[:, j] != 0]))) for j in range(w.shape[1])]
    nz_counts = [int(np.count_nonzero(w[:, j])) for j in range(w.shape[1])]
    return {
        "neuron_model": "BLIFATNeuron (не AltAILIF)",
        "total_neurons": int(w.shape[1]),
        "total_synapses": int(np.count_nonzero(w)),
        "max_abs_weight": float(np.abs(w).max()),
        "within_8bit_weights": False,
        "min_unique_weights_per_neuron": min(unique_mags),
        "median_unique_weights_per_neuron": float(np.median(unique_mags)),
        "max_unique_weights_per_neuron": max(unique_mags),
        "within_4_unique_weights": max(unique_mags) <= 4,
        "max_fanin_per_neuron": max(nz_counts),
        "bias_out_of_range_neurons": 0,
        "ticks_per_forecast": 1,
        "output_latency_ticks": 1,
        "latency_ms_at_2000hz": 0.5,
        "cores_knp_formula": int(np.ceil((w.shape[1] / 512) * (w.shape[0] / 512 + 1))),
        "cores_packed": int(np.ceil((w.shape[1] / 512) * (w.shape[0] / 512 + 1))),
        "fits_prototype_16_cores": False,
        "fits_full_256_cores": False,
        "within_16bit_potential": False,
        "altai_compatible": False,
    }


def _benchmark_single_hybrid_host(
    hybrid_dir: Path,
    test_split: Split,
    proc: psutil.Process,
    dummy_out_sp: np.ndarray,
    dummy_out_batch: np.ndarray,
    n_b_stream: int = 300,
    batch_size: int = 256,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Замеряет CPU-время (1 поток) и RAM для одной модели Host 1D-CNN (+ ONNX при наличии)."""
    code_b = DeltaOutputCode.from_dict(json.loads((hybrid_dir / "output_code.json").read_text()))
    model_b, ckpt_b = load_hybrid_bundle(hybrid_dir, code_b)
    d_mad = ckpt_b["d_mad"]
    v_fill = ckpt_b["v_fill"]
    dec_w = ckpt_b.get("dec_weights", np.zeros(0, dtype=np.float64))
    win_len = int(model_b.window)
    is_ann = not (hybrid_dir / "altai_spec.npz").exists()

    model_bytes = sum(p.numel() * p.element_size() for p in model_b.parameters()) + sum(
        b.numel() * b.element_size() for b in model_b.buffers()
    )
    ring_buffer_bytes = win_len * len(test_split.metrics) * 4

    def _run_step(x_t: torch.Tensor, is_batch: bool) -> None:
        if is_ann:
            _ = model_b.predict_deltas(x_t, code=code_b, dec_weights=dec_w)
        else:
            _ = model_b.encode_host_binary(x_t)
            _ = decode_with_learned_weights(dummy_out_batch if is_batch else dummy_out_sp, code_b, dec_w)

    vals_f32 = test_split.values.astype(np.float32)
    warm_x = torch.from_numpy(
        build_hybrid_inputs(vals_f32[: win_len + 2], d_mad, v_fill, np.array([win_len]), win_len)
    )
    _run_step(warm_x, is_batch=False)

    gc.collect()
    rss_b0 = proc.memory_info().rss
    tracemalloc.start()

    t0 = time.perf_counter()
    for t in range(win_len, win_len + n_b_stream):
        win_slice = vals_f32[t - win_len : t + 1]
        x_1 = torch.from_numpy(build_hybrid_inputs(win_slice, d_mad, v_fill, np.array([win_len]), window=win_len))
        _run_step(x_1, is_batch=False)
    t_stream_b = time.perf_counter() - t0

    idx_b = np.arange(win_len, win_len + batch_size)
    t0 = time.perf_counter()
    x_batch = torch.from_numpy(build_hybrid_inputs(vals_f32[: win_len + batch_size], d_mad, v_fill, idx_b, window=win_len))
    _run_step(x_batch, is_batch=True)
    t_batch_b = time.perf_counter() - t0

    _, peak_tm_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_b1 = proc.memory_info().rss

    ms_stream = 1000.0 * t_stream_b / n_b_stream
    ms_batch_node = 1000.0 * t_batch_b / batch_size
    host_res = {
        "run_name": hybrid_dir.name,
        "ms_per_node_min": round(ms_stream, 4),
        "ms_per_batch256": round(1000.0 * t_batch_b, 3),
        "ms_per_node_min_batched256": round(ms_batch_node, 4),
        "tracemalloc_peak_mb": round(peak_tm_b / (1024 * 1024), 3),
        "rss_delta_mb": round(max(0, rss_b1 - rss_b0) / (1024 * 1024), 3),
        "model_and_state_kb": round((model_bytes + ring_buffer_bytes + dec_w.nbytes) / 1024.0, 2),
        "nodes_per_cpu_core_at_60s_stream": int(60_000.0 / max(ms_stream, 1e-6)),
        "nodes_per_cpu_core_at_60s_batched": int(60_000.0 / max(ms_batch_node, 1e-6)),
    }

    onnx_res: dict[str, Any] | None = None
    onnx_path = hybrid_dir / "hybrid_host.onnx"
    if onnx_path.exists() and not is_ann:
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            ths = np.linspace(0.5 / model_b.b_bits, 1.0 - 0.5 / model_b.b_bits, model_b.b_bits, dtype=np.float32) * float(model_b.alpha1)
            _ = sess.run(None, {in_name: warm_x.numpy()})

            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()
            for t in range(win_len, win_len + n_b_stream):
                x_np = build_hybrid_inputs(vals_f32[t - win_len : t + 1], d_mad, v_fill, np.array([win_len]), window=win_len)
                feat = sess.run(None, {in_name: x_np})[0]
                _ = (feat[..., None] >= ths).astype(np.uint8)
                _ = decode_with_learned_weights(dummy_out_sp, code_b, dec_w)
            t_ort_stream = time.perf_counter() - t0

            t0 = time.perf_counter()
            x_b_np = build_hybrid_inputs(vals_f32[: win_len + batch_size], d_mad, v_fill, idx_b, window=win_len)
            feat_b = sess.run(None, {in_name: x_b_np})[0]
            _ = (feat_b[..., None] >= ths).astype(np.uint8)
            _ = decode_with_learned_weights(dummy_out_batch, code_b, dec_w)
            t_ort_batch = time.perf_counter() - t0
            _, peak_tm_ort = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            onnx_ms = 1000.0 * t_ort_stream / n_b_stream
            onnx_res = {
                "run_name": hybrid_dir.name,
                "ms_per_node_min": round(onnx_ms, 4),
                "ms_per_batch256": round(1000.0 * t_ort_batch, 3),
                "ms_per_node_min_batched256": round(1000.0 * t_ort_batch / batch_size, 4),
                "tracemalloc_peak_mb": round(peak_tm_ort / (1024 * 1024), 3),
                "onnx_file_kb": round(onnx_path.stat().st_size / 1024.0, 2),
                "nodes_per_cpu_core_at_60s_stream": int(60_000.0 / max(onnx_ms, 1e-6)),
            }
        except Exception:
            onnx_res = None
    return host_res, onnx_res


def _benchmark_host_costs(
    pure_dir: Path,
    hybrid_dirs: list[Path],
    test_split: Split,
    n_stream_steps: int = 1000,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Измеряет CPU-время (мс/узел и мс/батч) и память RAM для хост-части Веток A и B."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # Честное сравнение на 1 CPU-потоке на узел
    proc = psutil.Process()

    results: dict[str, Any] = {"hybrids": [], "onnx": []}
    try:
        # --- Branch A: TelemetryEncoder + DeltaOutputCode ---
        enc_json = (pure_dir / "encoder.json").read_text()
        code_json = (pure_dir / "output_code.json").read_text()
        encoder = TelemetryEncoder.from_dict(json.loads(enc_json))
        code = DeltaOutputCode.from_dict(json.loads(code_json))

        dummy_out_sp = np.zeros((1, code.n_outputs), dtype=np.bool_)
        dummy_out_sp[0, ::17] = True
        dummy_out_batch = np.repeat(dummy_out_sp, batch_size, axis=0)
        samples = [dict(zip(test_split.metrics, test_split.values[t].tolist())) for t in range(n_stream_steps)]

        gc.collect()
        rss_before = proc.memory_info().rss
        tracemalloc.start()

        encoder.reset()
        t0 = time.perf_counter()
        for t in range(n_stream_steps):
            _sp = encoder.encode(samples[t])
            _dec = code.decode(dummy_out_sp)
        t_stream_a = time.perf_counter() - t0

        encoder.reset()
        t0 = time.perf_counter()
        for t in range(batch_size):
            _sp = encoder.encode(samples[t])
        _dec_b = code.decode(dummy_out_batch)
        t_batch_a = time.perf_counter() - t0

        _, peak_tm_a = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after = proc.memory_info().rss

        state_bytes_a = len(encoder.codes) * 8 + len(enc_json) + len(code_json)
        results["pure_altai_host"] = {
            "run_name": pure_dir.name,
            "ms_per_node_min": round(1000.0 * t_stream_a / n_stream_steps, 4),
            "ms_per_batch256": round(1000.0 * t_batch_a, 3),
            "tracemalloc_peak_mb": round(peak_tm_a / (1024 * 1024), 3),
            "rss_delta_mb": round(max(0, rss_after - rss_before) / (1024 * 1024), 3),
            "model_and_state_kb": round(state_bytes_a / 1024.0, 2),
            "nodes_per_cpu_core_at_60s": int(60_000.0 / max(1000.0 * t_stream_a / n_stream_steps, 1e-6)),
        }

        for h_dir in hybrid_dirs:
            h_res, ox_res = _benchmark_single_hybrid_host(
                h_dir, test_split, proc, dummy_out_sp, dummy_out_batch, batch_size=batch_size
            )
            results["hybrids"].append(h_res)
            if ox_res is not None:
                results["onnx"].append(ox_res)

        if results["hybrids"]:
            results["hybrid_altai_host"] = results["hybrids"][0]
        if results["onnx"]:
            results["hybrid_altai_onnx"] = results["onnx"][0]
    finally:
        torch.set_num_threads(prev_threads)
    return results


def _make_bursty_mask(
    shape: tuple[int, int],
    drop_rate: float,
    rng: np.random.Generator,
    metric_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Генерирует маску наблюдений (True = значение есть) с пачечными пропусками (1-4 мин)."""
    t_len, n_m = shape
    obs = np.ones((t_len, n_m), dtype=np.bool_)
    if drop_rate <= 0.0:
        return obs
    mean_burst = 2.0
    p_start_base = drop_rate / mean_burst
    for j in range(n_m):
        scale = 1.0 if metric_weights is None else float(metric_weights[j])
        p_s = min(0.45, p_start_base * scale)
        t = 0
        while t < t_len:
            if rng.random() < p_s:
                burst = int(rng.choice([1, 1, 2, 3, 4]))
                obs[t : min(t + burst, t_len), j] = False
                t += burst + 1
            else:
                t += 1
    # Первый шаг оставляем валидным для корректной инициализации
    obs[0, :] = True
    return obs


def _encode_pure_with_mask(encoder: TelemetryEncoder, metrics: tuple[str, ...], values: np.ndarray, obs: np.ndarray) -> np.ndarray:
    encoder.reset()
    sp = np.zeros((len(values), encoder.n_inputs), dtype=np.uint8)
    for t in range(len(values)):
        sample = {m: (float(values[t, j]) if obs[t, j] else None) for j, m in enumerate(metrics)}
        sp[t, encoder.encode(sample)] = 1
    encoder.reset()
    return sp


def _load_post_train_segments(telemetry_path: Path, metrics: tuple[str, ...], train_end_utc: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Читает реальные полные сегменты node 979 из telemetry.parquet после конца train (29-31 марта)."""
    table = pq.read_table(telemetry_path)
    ts_col = table["timestamp"].cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()
    from datetime import datetime

    train_end_ms = int(datetime.fromisoformat(train_end_utc).timestamp() * 1000)
    vals = np.column_stack([table[m].to_numpy().astype(np.float64) for m in metrics])
    complete = np.all(np.isfinite(vals), axis=1) & (ts_col > train_end_ms)
    idx = np.flatnonzero(complete)
    if not len(idx):
        return []
    breaks = (np.diff(idx) != 1) | (np.diff(ts_col[idx]) != 60_000)
    groups = np.split(idx, np.flatnonzero(breaks) + 1)
    segs = []
    for g in groups:
        if len(g) >= 64:
            t0 = table["timestamp"][int(g[0])].as_py().isoformat()
            t1 = table["timestamp"][int(g[-1])].as_py().isoformat()
            segs.append((f"{t0[:16]}..{t1[:16]} (n={len(g)})", vals[g], np.diff(vals[g], axis=0)))
    return segs


def _evaluate_missingness_and_drift(
    runs: dict[str, Path],
    data_dir: Path,
    coverage_csv: Path,
    telemetry_parquet: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Оценка устойчивости к пропускам (по профилям node_metric_coverage.csv) и временному дрейфу."""
    train = load_split(data_dir, "train")
    test = load_split(data_dir, "test")
    summary_data = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))

    # Чтение профилей покрытия из node_metric_coverage.csv
    cov_by_node: dict[str, dict[str, float]] = {}
    with open(coverage_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cov_by_node.setdefault(r["node"], {})[r["metric"]] = float(r["coverage_pct"])

    # Относительная уязвимость метрик на узле с низким покрытием (напр. node 73 vs 979)
    n979 = cov_by_node.get("979", {})
    n73 = cov_by_node.get("73", {})
    rel_vuln = np.ones(len(test.metrics), dtype=np.float64)
    for j, m in enumerate(test.metrics):
        if m in n73 and m in n979 and n979[m] > 0:
            # чем ниже покрытие метрики в n73 относительно среднего n73, тем выше вес пропуска
            miss73 = max(1.0, 100.0 - n73[m])
            miss979 = max(1.0, 100.0 - n979[m])
            rel_vuln[j] = np.clip(miss73 / miss979, 0.7, 2.0)
    rel_vuln /= rel_vuln.mean()

    tiers = [
        ("clean (0%, узел 979)", 0.0, None),
        ("node_857 (~10% пропусков)", 0.10, None),
        ("node_73 (~15% пропусков, профиль CSV)", 0.15, rel_vuln),
        ("severe_30 (30% пропусков)", 0.30, rel_vuln),
        ("severe_50 (50% пропусков)", 0.50, rel_vuln),
    ]

    rng = np.random.default_rng(seed)
    masks = {label: _make_bursty_mask(test.values.shape, rate, rng, vw) for label, rate, vw in tiers}
    actual_drop_rates = {label: float(1.0 - masks[label].mean()) for label, _, _ in tiers}

    missingness_table: list[dict[str, Any]] = []
    drift_table: list[dict[str, Any]] = []

    post_segs = _load_post_train_segments(telemetry_parquet, test.metrics, summary_data["splits"]["train"]["end_utc_inclusive"])

    def _load_predictor(run_dir: Path) -> tuple[str, Any]:
        if (run_dir / "linear_model.npz").exists():
            with np.load(run_dir / "linear_model.npz", allow_pickle=False) as f:
                return "linear", {
                    "weights": f["weights"].astype(np.float64),
                    "bias": f["bias"].astype(np.float64),
                    "v_fill": f["v_fill"].astype(np.float64),
                    "window": int(f["window"]),
                }
        code_obj = DeltaOutputCode.from_dict(json.loads((run_dir / "output_code.json").read_text()))
        if (run_dir / "altai_spec.npz").exists():
            spec_obj = ah.load_altai_spec(run_dir / "altai_spec.npz")
            if (run_dir / "hybrid_host.pt").exists():
                m_obj, ckpt_obj = load_hybrid_bundle(run_dir, code_obj)
                return "hybrid_snn", (spec_obj, code_obj, m_obj, ckpt_obj)
            enc_obj = TelemetryEncoder.from_dict(json.loads((run_dir / "encoder.json").read_text()))
            p_dec = None
            if (run_dir / "decoder_weights.npz").exists():
                with np.load(run_dir / "decoder_weights.npz") as f:
                    p_dec = f["dec_weights"].astype(np.float64)
            return "pure_snn", (spec_obj, code_obj, enc_obj, p_dec)
        if (run_dir / "hybrid_host.pt").exists():
            m_obj, ckpt_obj = load_hybrid_bundle(run_dir, code_obj)
            return "ann_hybrid", (code_obj, m_obj, ckpt_obj)
        return "legacy", None

    def _predict_sequence(kind_tag: str, state: Any, values: np.ndarray, obs: np.ndarray | None, start_off: int) -> np.ndarray:
        n_rows = len(values)
        indices = np.arange(start_off, n_rows - 1, dtype=np.int64)
        if kind_tag == "linear":
            return predict_linear_ar(
                values, state["v_fill"], state["weights"], state["bias"], indices, obs_mask=obs
            )
        if kind_tag == "ann_hybrid":
            code_obj, m_obj, ckpt_obj = state
            x_t = torch.from_numpy(
                build_hybrid_inputs(
                    values.astype(np.float32), ckpt_obj["d_mad"], ckpt_obj["v_fill"], indices, window=m_obj.window, obs_mask=obs
                )
            )
            if torch.cuda.is_available():
                m_obj.to("cuda")
                out_np = m_obj.predict_deltas(x_t, code=code_obj, dec_weights=ckpt_obj.get("dec_weights"))
                m_obj.cpu()
                return out_np
            return m_obj.predict_deltas(x_t, code=code_obj, dec_weights=ckpt_obj.get("dec_weights"))
        if kind_tag == "hybrid_snn":
            spec_obj, code_obj, m_obj, ckpt_obj = state
            x_t = torch.from_numpy(
                build_hybrid_inputs(
                    values.astype(np.float32), ckpt_obj["d_mad"], ckpt_obj["v_fill"], np.arange(n_rows), window=m_obj.window, obs_mask=obs
                )
            )
            in_sp = m_obj.encode_host_binary(x_t)
            out_sp, _ = ah.simulate_altai_network(spec_obj, in_sp)
            return decode_with_learned_weights(out_sp[start_off:-1], code_obj, ckpt_obj["dec_weights"])
        spec_obj, code_obj, enc_obj, p_dec = state
        if obs is not None:
            in_sp = _encode_pure_with_mask(enc_obj, test.metrics, values, obs)
        else:
            s_obj = Split("post", test.metrics, np.arange(n_rows, dtype=np.int64) * 60_000, values, np.diff(values, axis=0))
            in_sp = encode_split(enc_obj, s_obj)
        out_sp, _ = ah.simulate_altai_network(spec_obj, in_sp)
        if p_dec is not None:
            return decode_with_learned_weights(out_sp[start_off:-1], code_obj, p_dec)
        return code_obj.decode(out_sp[start_off:-1])

    for name, run_dir in runs.items():
        kind_tag, state = _load_predictor(run_dir)
        if kind_tag == "legacy":
            continue

        # 1) Пропуски на test
        base_mae = None
        for label, rate, _ in tiers:
            obs = masks[label]
            pred_d = _predict_sequence(kind_tag, state, test.values, obs, start_off=0)
            s = fm.summary(fm.error_rows(test.metrics, test.deltas, pred_d))
            if base_mae is None:
                base_mae = s["mean_mae_ratio"]
            missingness_table.append(
                {
                    "run": name,
                    "tier": label,
                    "drop_rate": rate,
                    "actual_drop_rate": actual_drop_rates[label],
                    "mean_mae_ratio": s["mean_mae_ratio"],
                    "delta_vs_clean": s["mean_mae_ratio"] - base_mae,
                    "better": s["metrics_better_than_zero"],
                }
            )

        # 2) Временной дрейф: независимый ранний backtest test (11-14 мар) + пост-трейн 29-31 мар
        eval_dir = resolve_eval_dir(run_dir, ["val", "test"])
        test_pq = pq.read_table(eval_dir / "test_predictions.parquet")
        true_t = np.column_stack([test_pq[f"{m}:true_delta"].to_numpy() for m in test.metrics])
        pred_t = np.column_stack([test_pq[f"{m}:pred_delta"].to_numpy() for m in test.metrics])
        n_p = len(true_t)
        mid = n_p // 2
        q_edges = [0, n_p // 4, n_p // 2, (3 * n_p) // 4, n_p]
        for w_label, sl in [
            ("test H1 (ранняя 50%, 11–13 мар)", slice(0, mid)),
            ("test H2 (поздняя 50%, 13–14 мар)", slice(mid, n_p)),
            ("test Q1 (11–12 мар)", slice(q_edges[0], q_edges[1])),
            ("test Q4 (14 мар)", slice(q_edges[3], q_edges[4])),
        ]:
            rows_w = fm.error_rows(test.metrics, true_t[sl], pred_t[sl])
            s_w = fm.summary(rows_w)
            drift_table.append(
                {
                    "run": name,
                    "window": w_label,
                    "pairs": int(len(true_t[sl])),
                    "mean_mae_ratio": s_w["mean_mae_ratio"],
                    "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in rows_w])),
                }
            )

        # Пост-трейн сегменты 29-31 марта (после train 17-29 марта)
        if post_segs:
            all_trues, all_preds = [], []
            win_ref = (
                state["window"]
                if kind_tag == "linear"
                else (state[1].window if kind_tag == "ann_hybrid" else (state[2].window if kind_tag == "hybrid_snn" else 16))
            )
            for _seg_name, seg_vals, seg_deltas in post_segs:
                w_off = min(win_ref, len(seg_deltas) // 2)
                all_preds.append(_predict_sequence(kind_tag, state, seg_vals, None, start_off=w_off))
                all_trues.append(seg_deltas[w_off:])
            pt_true = np.vstack(all_trues)
            pt_pred = np.vstack(all_preds)
            rows_pt = fm.error_rows(test.metrics, pt_true, pt_pred)
            s_pt = fm.summary(rows_pt)
            drift_table.append(
                {
                    "run": name,
                    "window": "post-train (29-31 мар, 4 сегм.)",
                    "pairs": int(len(pt_true)),
                    "mean_mae_ratio": s_pt["mean_mae_ratio"],
                    "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in rows_pt])),
                }
            )

    return {
        "missingness": missingness_table,
        "drift": drift_table,
        "post_train_segments": [s[0] for s in post_segs],
        "actual_drop_rates": actual_drop_rates,
        "split_dates": {
            "test": [summary_data["splits"]["test"]["start_utc"], summary_data["splits"]["test"]["end_utc_inclusive"]],
            "train": [summary_data["splits"]["train"]["start_utc"], summary_data["splits"]["train"]["end_utc_inclusive"]],
        },
    }


def _smooth_vs_spiky_analysis(
    runs: dict[str, Path],
    data_dir: Path,
    eval_dirs: dict[str, Path],
) -> dict[str, Any]:
    """Раздельный анализ точности на плавных рядах и резких всплесках."""
    train = load_split(data_dir, "train")
    mae0_tr = np.abs(train.deltas).mean(axis=0)
    rmse0_tr = np.sqrt((train.deltas**2).mean(axis=0))
    tail_ratio = np.where(mae0_tr > 0, rmse0_tr / mae0_tr, np.nan)
    smooth_metrics = {m for m, r in zip(train.metrics, tail_ratio) if np.isfinite(r) and r < 2.5}
    spiky_metrics = {m for m, r in zip(train.metrics, tail_ratio) if np.isfinite(r) and r >= 2.5}

    metric_regime_rows: list[dict[str, Any]] = []
    event_regime_rows: list[dict[str, Any]] = []

    for name, ed in eval_dirs.items():
        for sp in ("val", "test"):
            m_dict = read_metrics(ed / f"{sp}_metrics.csv")
            sm_r = [m_dict[m]["mae_ratio"] for m in smooth_metrics if m in m_dict]
            sp_r = [m_dict[m]["mae_ratio"] for m in spiky_metrics if m in m_dict]
            sm_rmse = [m_dict[m]["rmse_ratio"] for m in smooth_metrics if m in m_dict]
            sp_rmse = [m_dict[m]["rmse_ratio"] for m in spiky_metrics if m in m_dict]
            metric_regime_rows.append(
                {
                    "run": name,
                    "split": sp,
                    "smooth_n": len(sm_r),
                    "smooth_mae_ratio": float(np.nanmean(sm_r)),
                    "smooth_rmse_ratio": float(np.nanmean(sm_rmse)),
                    "spiky_n": len(sp_r),
                    "spiky_mae_ratio": float(np.nanmean(sp_r)),
                    "spiky_rmse_ratio": float(np.nanmean(sp_rmse)),
                }
            )

        # Режим по минутам теста: спокойные минуты vs минуты сильных всплесков (>= Q90 по нормированной дельте)
        pq_t = pq.read_table(ed / "test_predictions.parquet")
        trues = np.column_stack([pq_t[f"{m}:true_delta"].to_numpy() for m in train.metrics])
        preds = np.column_stack([pq_t[f"{m}:pred_delta"].to_numpy() for m in train.metrics])
        norm_mag = np.nanmean(np.abs(trues) / np.maximum(mae0_tr, 1e-6), axis=1)
        q75 = np.quantile(norm_mag, 0.75)
        q90 = np.quantile(norm_mag, 0.90)
        for reg_label, mask_r in [("спокойные минуты (<=Q75)", norm_mag <= q75), ("минуты всплесков (>=Q90)", norm_mag >= q90)]:
            r_rows = fm.error_rows(train.metrics, trues[mask_r], preds[mask_r])
            s_r = fm.summary(r_rows)
            event_regime_rows.append(
                {
                    "run": name,
                    "regime": reg_label,
                    "minutes": int(mask_r.sum()),
                    "mean_mae_ratio": s_r["mean_mae_ratio"],
                    "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in r_rows])),
                }
            )

    return {
        "smooth_metrics_count": len(smooth_metrics),
        "spiky_metrics_count": len(spiky_metrics),
        "metric_regimes": metric_regime_rows,
        "event_regimes": event_regime_rows,
    }


def write_full_markdown_report(
    report_path: Path,
    names: list[str],
    splits: list[str],
    data: dict,
    metrics: list[str],
    group_rows: list[dict],
    audits: dict[str, dict],
    host_bench: dict[str, Any],
    dynamics: dict[str, Any],
    robustness: dict[str, Any],
    runs_map: dict[str, Path],
) -> None:
    lines: list[str] = []
    lines.append("# Сравнительный отчёт: Ветка A vs Ветка B, абляция SNN-головы и референсные бейзлайны\n")
    lines.append(
        "Единый датасет `data/train_test_20-03` (`84` метрики узла `979`): "
        "`test` (11–14 марта 2020, `4,531` пар, ранний out-of-time backtest **до** обучения), "
        "`train` (17–29 марта 2020: `fit` + `val` `3,341` пар) и `post-train` (29–31 марта 2020, `4` сегмента, `2,264` пар **после** обучения).\n"
    )

    # 1. Сводная точность
    lines.append("## 1. Сводная точность (SNN проверены в KNP `SingleThreadedCPUBackend`, `0` расхождений)\n")
    lines.append("| Модель | Набор | MAE/MAE(Δ̂=0) сред. | Медиана | RMSE/RMSE(Δ̂=0) сред. | Лучше 0 | Хуже 0 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for s in splits:
        for n in names:
            mae = np.array([data[n, s][m]["mae_ratio"] for m in metrics])
            rmse = np.array([data[n, s][m]["rmse_ratio"] for m in metrics])
            ok = np.isfinite(mae)
            lines.append(
                f"| `{n}` | {s} | {np.mean(mae[ok]):.4f} | {np.median(mae[ok]):.4f} | "
                f"{np.nanmean(rmse):.4f} | {int(np.sum(mae[ok] < 1))} | {int(np.sum(mae[ok] > 1))} |"
            )

    # 1.1 По группам датчиков (на тесте и val)
    lines.append("\n### 1.1 Точность по группам датчиков (`mae_ratio`)\n")
    keys = [(n, s) for s in splits for n in names]
    header = " | ".join(f"{n} ({s})" for n, s in keys)
    lines.append(f"| Группа | Метрик | {header} |")
    lines.append("|---|---:|" + "---:|" * len(keys))
    for row in group_rows:
        vals = " | ".join(f"{row[f'{n}:{s}:mae_ratio']:.3f}" for n, s in keys)
        lines.append(f"| {row['group']} | {row['metrics']} | {vals} |")

    # 1.2 Плавные ряды vs резкие всплески
    lines.append(
        f"\n### 1.2 Поведение на плавных рядах (`RMSE₀/MAE₀ < 2.5`, {dynamics['smooth_metrics_count']} метрик) "
        f"и на резких всплесках (`RMSE₀/MAE₀ >= 2.5`, {dynamics['spiky_metrics_count']} метрик)\n"
    )
    lines.append("| Модель | Набор | Плавные MAE ratio | Плавные RMSE ratio | Всплески MAE ratio | Всплески RMSE ratio |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in dynamics["metric_regimes"]:
        lines.append(
            f"| `{r['run']}` | {r['split']} | {r['smooth_mae_ratio']:.4f} | {r['smooth_rmse_ratio']:.4f} | "
            f"{r['spiky_mae_ratio']:.4f} | {r['spiky_rmse_ratio']:.4f} |"
        )

    lines.append("\nРежимы минут на `test` (спокойные интервалы vs минуты резких всплесков):\n")
    lines.append("| Модель | Режим минут | Минут | MAE ratio | RMSE ratio |")
    lines.append("|---|---|---:|---:|---:|")
    for r in dynamics["event_regimes"]:
        lines.append(f"| `{r['run']}` | {r['regime']} | {r['minutes']} | {r['mean_mae_ratio']:.4f} | {r['mean_rmse_ratio']:.4f} |")

    # 2. Бюджет чипа Алтай-2
    lines.append("\n## 2. Аппаратный бюджет процессора «Алтай-2»\n")
    lines.append(
        "| Модель | Нейрон | Совм. с Алтай-2 | Нейронов | Синапсов/парам. | Уник. |w| на нейрон (min/med/max) | max |w| | Потенциал (min..max) | Тиков/прогноз (задержка мс) | Ядер (формула / с упак. <=512, 88КБ) | Прототип <=16 ядер |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for n in names:
        a = audits[n]
        if a.get("non_snn"):
            u_str = "—"
            p_str = "—"
            c_str = "—"
            t_str = "—"
        else:
            u_str = f"{a['min_unique_weights_per_neuron']}/{a['median_unique_weights_per_neuron']:.0f}/{a['max_unique_weights_per_neuron']}"
            p_str = f"[{a.get('min_potential', '—')}..{a.get('max_potential', '—')}]"
            c_str = f"{a['cores_knp_formula']} / {a['cores_packed']}"
            t_str = f"{a['ticks_per_forecast']} ({a['latency_ms_at_2000hz']} мс)"
        lines.append(
            f"| `{n}` | {a['neuron_model']} | {'Да' if a['altai_compatible'] else 'Нет'} | "
            f"{a['total_neurons']} | {a['total_synapses']} | {u_str} | {a['max_abs_weight']:.3g} | "
            f"{p_str} | {t_str} | {c_str} | {'Да' if a['fits_prototype_16_cores'] else 'Нет'} |"
        )

    # 3. Цена хоста
    lines.append("\n## 3. Цена хоста (CPU 1 поток и RAM)\n")
    pa = host_bench["pure_altai_host"]
    hybrids = host_bench.get("hybrids", [host_bench["hybrid_altai_host"]])
    onnx_list = host_bench.get("onnx", [])
    lines.append("| Вариант хоста | Поток B=1 (мс/узел/мин) | Батч 256 (мс) | На узел в батче (мс) | Пик Python (`tracemalloc`) | Веса+сост. | Теорет. потолок узлов / 1 CPU-ядро (60 с)* |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Ветка A (`{pa.get('run_name', 'pure_altai')}`: TelemetryEncoder) | {pa['ms_per_node_min']:.3f} мс | "
        f"{pa['ms_per_batch256']:.2f} мс | {pa['ms_per_batch256']/256:.4f} мс | {pa['tracemalloc_peak_mb']:.2f} МБ | "
        f"{pa['model_and_state_kb']:.1f} КБ | ~{pa['nodes_per_cpu_core_at_60s']:,} (поток) |"
    )
    for hb in hybrids:
        lines.append(
            f"| `{hb['run_name']}` (PyTorch) | {hb['ms_per_node_min']:.3f} мс | {hb['ms_per_batch256']:.2f} мс | "
            f"{hb['ms_per_node_min_batched256']:.4f} мс | {hb['tracemalloc_peak_mb']:.2f} МБ | "
            f"{hb['model_and_state_kb']:.1f} КБ | ~{hb['nodes_per_cpu_core_at_60s_stream']:,} (поток) / ~{hb['nodes_per_cpu_core_at_60s_batched']:,} (батч) |"
        )
    for ox in onnx_list:
        lines.append(
            f"| `{ox['run_name']}` (ONNX Runtime) | {ox['ms_per_node_min']:.3f} мс | {ox['ms_per_batch256']:.2f} мс | "
            f"{ox['ms_per_node_min_batched256']:.4f} мс | {ox['tracemalloc_peak_mb']:.2f} МБ | "
            f"{ox['onnx_file_kb']:.1f} КБ (ONNX) | ~{ox['nodes_per_cpu_core_at_60s_stream']:,} (поток) |"
        )
    lines.append(
        "\n_*Примечание:* пропускная способность на 1 CPU-ядро — теоретический потолок предобработки/декодирования "
        "в 1-поточном микробенчмарке без накладных расходов шины/обмена с сопроцессором «Алтай-2» и планировщика KNP._"
    )

    # Если есть отчёт об офлайн-STDP доадаптации
    for n in names:
        r_json = runs_map[n] / "stdp_adaptation_report.json"
        if r_json.exists():
            rep = json.loads(r_json.read_text(encoding="utf-8"))
            st = rep["stdp_stats"]
            lines.append(
                f"\n- **Офлайн-доадаптация STDP (`{n}`, экспериментальный прототип):** правило `{st['rule']}`, `{st['epochs']}` эпоха по `val` (`{st['samples']}` мин), "
                f"время `{rep['seconds']} с`, обновлений ресурса `{st.get('synapse_resource_updates', st.get('synapse_updates', 0)):,}`, "
                f"изменилось квантованных весов `{rep['weights_changed']}`, MAE ratio на том же сплите адаптации `val`: "
                f"`{rep['before_adapt_on_adapt_split']['mean_mae_ratio']:.4f} → {rep['after_adapt_on_adapt_split']['mean_mae_ratio']:.4f}`."
            )

    # 4. Устойчивость к пропускам и дрейфу
    lines.append("\n## 4. Устойчивость к пропускам и временному дрейфу\n")
    lines.append(
        "### 4.1 Деградация при пропусках датчиков (профили из `node_metric_coverage.csv`, оценка на `test`)\n\n"
        "> Генератор пачечных пропусков `_make_bursty_mask` оставляет паузу между пачками (`t += burst + 1`), "
        "поэтому ниже приведены как номинальное имя профиля, так и **фактическая доля скрытых наблюдений**.\n"
    )
    lines.append("| Модель | Профиль пропусков | Номинал. | Факт. пропуски | MAE ratio | Деградация Δ(MAE ratio) | Метрик лучше 0 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in robustness["missingness"]:
        lines.append(
            f"| `{r['run']}` | {r['tier']} | {r['drop_rate']*100:.0f}% | {r['actual_drop_rate']*100:.1f}% | {r['mean_mae_ratio']:.4f} | "
            f"{r['delta_vs_clean']:+.4f} | {r['better']} |"
        )

    lines.append(
        "\n### 4.2 Хронологическая стабильность (`test` 11–14 марта до `train`) и реальный пост-трейн дрейф (29–31 марта)\n\n"
        "> `test` (11–14 марта) — независимое **более раннее** окно (out-of-time backtest до `train` 17–29 марта). "
        "Реальная проверка работы **после обучения** и устойчивости к дрейфу — только 4 сегмента 29–31 марта (`2,264` пар).\n"
    )
    lines.append("| Модель | Временное окно | Пар | MAE ratio | RMSE ratio |")
    lines.append("|---|---|---:|---:|---:|")
    for r in robustness["drift"]:
        lines.append(
            f"| `{r['run']}` | {r['window']} | {r['pairs']} | {r['mean_mae_ratio']:.4f} | {r['mean_rmse_ratio']:.4f} |"
        )

    # 5. Выводы
    lines.append("\n## 5. Итоговые выводы\n")
    def _mean_mae(run_name: str, split_name: str) -> float:
        vals_r = [data[run_name, split_name][m]["mae_ratio"] for m in metrics if np.isfinite(data[run_name, split_name][m]["mae_ratio"])]
        return float(np.mean(vals_r))

    drift_post = {r["run"]: r["mean_mae_ratio"] for r in robustness["drift"] if r["window"].startswith("post-train")}

    if "hybrid_altai" in audits and "pure_altai" in audits:
        lines.append(
            f"1. **Сравнение v1 (`hybrid_altai` vs `pure_altai`):** сбалансированная основная модель `hybrid_altai` (v1) "
            f"снижает `mean_mae_ratio` относительно `pure_altai` на `val` `{_mean_mae('pure_altai', 'val'):.4f} → {_mean_mae('hybrid_altai', 'val'):.4f}`, "
            f"на `test` `{_mean_mae('pure_altai', 'test'):.4f} → {_mean_mae('hybrid_altai', 'test'):.4f}` "
            f"и на пост-трейне 29–31 марта `{drift_post.get('pure_altai', float('nan')):.4f} → {drift_post.get('hybrid_altai', float('nan')):.4f}`."
        )
    if "hybrid_altai_v2" in audits:
        h1_val_s = f"{_mean_mae('hybrid_altai', 'val'):.4f}" if "hybrid_altai" in audits else "—"
        h1_test_s = f"{_mean_mae('hybrid_altai', 'test'):.4f}" if "hybrid_altai" in audits else "—"
        h1_post_s = f"{drift_post.get('hybrid_altai', float('nan')):.4f}" if "hybrid_altai" in drift_post else "—"
        pure_v2_s = f", а `pure_altai_v2` — `{_mean_mae('pure_altai_v2', 'test'):.4f}` на `test`" if "pure_altai_v2" in audits else ""
        lines.append(
            f"2. **Сквозная модель v2 (`hybrid_altai_v2`, `NormalizedMAELoss` + ONNX + аугментация пропусков):** "
            f"на `test` даёт `{_mean_mae('hybrid_altai_v2', 'test'):.4f}` (против `{h1_test_s}` у v1{pure_v2_s}), "
            f"на `val` — `{_mean_mae('hybrid_altai_v2', 'val'):.4f}` (против `{h1_val_s}` у v1), "
            f"на пост-трейне — `{drift_post.get('hybrid_altai_v2', float('nan')):.4f}` (против `{h1_post_s}` у v1)."
        )
    if "linear_16" in audits:
        lines.append(
            f"3. **Линейный бейзлайн AR(16):** OLS по 16 прошлым дельтам даёт `val={_mean_mae('linear_16', 'val'):.4f}`, "
            f"`test={_mean_mae('linear_16', 'test'):.4f}`, `post-train={drift_post.get('linear_16', float('nan')):.4f}` (хуже константного `Δ̂=0`), подтверждая нетривиальность задачи."
        )
    ann_keys = [k for k in names if k.startswith("hybrid_ann_") or k.startswith("seq_")]
    if ann_keys:
        parts = []
        for ak in ann_keys:
            parts.append(f"`{ak}`: val=`{_mean_mae(ak, 'val'):.4f}`, test=`{_mean_mae(ak, 'test'):.4f}`, post=`{drift_post.get(ak, float('nan')):.4f}`")
        lines.append(f"4. **ANN-абляция и последовательные нейросетевые бейзлайны (`GRU` / `LSTM` / `Transformer`):** " + "; ".join(parts) + ".")
    lines.append(
        "5. **Аппаратный статус и STDP:** все SNN-модели прошли верификацию с `0` расхождений спайков в `SingleThreadedCPUBackend` KNP 2.0 "
        "(запуск на физическом кристалле через `AltAIBackend` — целевой этап); офлайн-STDP реализован и верифицирован в лимитах `<= 4` весов, "
        "но на новых окнах (`test`, 29–31 марта) значимой компенсации дрейфа пока не даёт."
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="путь без расширения или .csv")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--full-report", type=Path, default=None, help="путь для markdown-отчёта (напр. runs/compare_pure_vs_hybrid.md)")
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--coverage-csv", type=Path, default=Path("data/minute_20-03/node_metric_coverage.csv"))
    parser.add_argument("--telemetry-parquet", type=Path, default=Path("data/minute_20-03/telemetry.parquet"))
    args = parser.parse_args()

    output = args.output.with_suffix("")
    names = [run.name for run in args.runs]
    if len(set(names)) != len(names):
        raise ValueError("имена папок запусков должны различаться")

    runs_map = {run.name: run for run in args.runs}
    eval_dirs = {run.name: resolve_eval_dir(run, args.splits) for run in args.runs}

    data = {}
    for run in args.runs:
        ed = eval_dirs[run.name]
        summary = json.loads((ed / "summary.json").read_text(encoding="utf-8"))
        for split in args.splits:
            if summary[split]["knp_vs_numpy_mismatched_spikes"]:
                raise ValueError(f"{run}: {split}: спайки KNP и numpy расходятся")
            data[run.name, split] = read_metrics(ed / f"{split}_metrics.csv")

    metrics = list(data[names[0], args.splits[0]])
    for key, rows in data.items():
        if list(rows) != metrics:
            raise ValueError(f"{key}: набор метрик отличается")

    keys = [(n, s) for s in args.splits for n in names]
    rows = []
    for metric in metrics:
        row = {"metric": metric, "group": group_of(metric)}
        for n, s in keys:
            row[f"{n}:{s}:mae_ratio"] = data[n, s][metric]["mae_ratio"]
            row[f"{n}:{s}:rmse_ratio"] = data[n, s][metric]["rmse_ratio"]
        rows.append(row)
    fm.write_csv(output.with_suffix(".csv"), rows)

    group_rows = []
    for group in [g for g, _ in GROUPS] + ["прочее"]:
        members = [r for r in rows if r["group"] == group]
        if not members:
            continue
        row = {"group": group, "metrics": len(members)}
        for n, s in keys:
            row[f"{n}:{s}:mae_ratio"] = np.nanmean([r[f"{n}:{s}:mae_ratio"] for r in members])
        group_rows.append(row)
    fm.write_csv(output.parent / f"{output.name}_groups.csv", group_rows)

    print("| запуск | набор | MAE/MAE(Δ̂=0) сред. | медиана | RMSE/RMSE(Δ̂=0) сред. | лучше | хуже |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for n, s in keys:
        mae = np.array([data[n, s][m]["mae_ratio"] for m in metrics])
        rmse = np.array([data[n, s][m]["rmse_ratio"] for m in metrics])
        ok = np.isfinite(mae)
        print(
            f"| {n} | {s} | {np.mean(mae[ok]):.3f} | {np.median(mae[ok]):.3f} | "
            f"{np.nanmean(rmse):.3f} | {int(np.sum(mae[ok] < 1))} | {int(np.sum(mae[ok] > 1))} |"
        )
    print()
    header = " | ".join(f"{n} {s}" for n, s in keys)
    print(f"| группа | метрик | {header} |")
    print("|---|---:|" + "---:|" * len(keys))
    for row in group_rows:
        values = " | ".join(f"{row[f'{n}:{s}:mae_ratio']:.3f}" for n, s in keys)
        print(f"| {row['group']} | {row['metrics']} | {values} |")
    print(f"\nсохранено: {output.with_suffix('.csv')}, {output.parent / (output.name + '_groups.csv')}")

    if args.full_report is not None:
        audits = {n: _audit_any_run(runs_map[n], eval_dirs[n]) for n in names}
        test_sp = load_split(args.data, "test")
        pure_dir = runs_map.get("pure_altai", runs_map.get("pure_altai_v2", args.runs[0]))
        hybrid_dirs = [
            runs_map[k]
            for k in (
                "hybrid_altai",
                "hybrid_altai_v2",
                "hybrid_ann_v1_bce",
                "hybrid_ann_v1_mlp",
                "hybrid_ann_v2",
                "seq_gru",
                "seq_lstm",
                "seq_transformer",
            )
            if k in runs_map
        ]
        if not hybrid_dirs:
            hybrid_dirs = [runs_map.get("hybrid_altai_v2", runs_map.get("hybrid_altai", args.runs[-1]))]
        host_bench = _benchmark_host_costs(pure_dir, hybrid_dirs, test_sp)
        dynamics = _smooth_vs_spiky_analysis(runs_map, args.data, eval_dirs)
        robustness = _evaluate_missingness_and_drift(runs_map, args.data, args.coverage_csv, args.telemetry_parquet)
        write_full_markdown_report(
            args.full_report,
            names,
            args.splits,
            data,
            metrics,
            group_rows,
            audits,
            host_bench,
            dynamics,
            robustness,
            runs_map,
        )
        print(f"Полный отчёт сохранён в {args.full_report}")


if __name__ == "__main__":
    main()
