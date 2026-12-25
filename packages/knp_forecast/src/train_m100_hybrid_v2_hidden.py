"""Train and evaluate 2-layer AltAILIF heads (reset vs stateful memory) on M100 CPU."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

import altai_hardware as ah
from hybrid_model import load_hybrid_bundle, save_hybrid_v2_bundle
from m100_hybrid_inputs import cpu_windows
from output_code import DeltaOutputCode
from torch_altai import altai_layers_from_spec, export_to_altai_spec, forward_altai_layers
from train_m100_cpu import (
    FEATURES,
    MINUTE,
    TARGET,
    TEMP_THRESHOLDS,
    fit_baselines,
    input_features,
    load_segments,
    score,
    write_json,
)
from train_m100_hybrid_v2 import fit_normalization
from train_torch_altai import EndToEndHybridV2

CALIBRATION_WINDOW_MINUTES = 30
MIN_CALIBRATION_OBS = 15
MINUTE_MS = 60_000


@dataclass(frozen=True)
class ContiguousSegment:
    """One contiguous minute-grid telemetry segment for a single device."""

    device_id: str
    timestamps_ms: np.ndarray  # (N,) int64 UTC ms
    values: np.ndarray         # (N, 4): cpu_temp_c, cpu_util_pct, mem_used_pct, target_cpu_temp_c


def load_segments_with_timestamps(path: Path) -> list[ContiguousSegment]:
    """Load contiguous per-device minute segments matching train_m100_cpu.load_segments."""
    measurements = (TARGET, *FEATURES[1:], "target_cpu_temp_c")
    table = pq.read_table(path, columns=["device_id", "timestamp", *measurements])
    devices = table["device_id"].to_numpy()
    timestamps_ns = np.asarray(
        [t.removesuffix("Z") for t in table["timestamp"].to_pylist()],
        dtype="datetime64[ns]",
    )
    if not len(devices) or any(not device for device in devices) or np.any(np.isnat(timestamps_ns)):
        raise ValueError(f"{path}: missing devices or timestamps")
    order = np.lexsort((timestamps_ns, devices))
    devices, timestamps_ns = devices[order], timestamps_ns[order]
    values = np.column_stack([table[c].to_numpy() for c in measurements])[order]
    same_device = devices[:-1] == devices[1:]
    elapsed = np.diff(timestamps_ns)
    if np.any(same_device & (elapsed == np.timedelta64(0, "ns"))):
        raise ValueError(f"{path}: duplicate device timestamps")
    breaks = np.flatnonzero(~same_device | (elapsed != MINUTE)) + 1
    bounds = [0, *breaks, len(devices)]
    ts_ms = timestamps_ns.astype("datetime64[ms]").astype(np.int64)
    return [
        ContiguousSegment(str(devices[a]), ts_ms[a:b], values[a:b])
        for a, b in zip(bounds, bounds[1:])
    ]


def calibrate_prefix_segments(
    segments: list[ContiguousSegment],
    *,
    window_minutes: int = CALIBRATION_WINDOW_MINUTES,
    min_obs: int = MIN_CALIBRATION_OBS,
) -> tuple[list[ContiguousSegment], dict[str, float], list[dict[str, Any]]]:
    """Calibrate unseen devices on [start, start + window_minutes) and drop calibration prefix."""
    by_dev: dict[str, list[ContiguousSegment]] = {}
    for seg in segments:
        by_dev.setdefault(seg.device_id, []).append(seg)

    win_ms = int(window_minutes) * MINUTE_MS
    baselines: dict[str, float] = {}
    eval_segments: list[ContiguousSegment] = []
    manifest: list[dict[str, Any]] = []

    for dev in sorted(by_dev):
        dev_segs = sorted(by_dev[dev], key=lambda s: int(s.timestamps_ms[0]))
        start_ms = int(dev_segs[0].timestamps_ms[0])
        cutoff_ms = start_ms + win_ms
        cal_parts = [
            s.values[(s.timestamps_ms < cutoff_ms) & np.isfinite(s.values[:, 0]), 0]
            for s in dev_segs
        ]
        obs = np.concatenate(cal_parts) if cal_parts else np.empty(0, dtype=np.float64)
        if int(obs.size) < min_obs:
            raise ValueError(f"{dev}: only {obs.size} temperature observations in {window_minutes}m calibration prefix")
        t_base = float(np.median(obs))
        baselines[dev] = t_base
        manifest.append({
            "device_id": dev,
            "n_observations": int(obs.size),
            "t_base_c": t_base,
            "start_ms": start_ms,
            "cutoff_ms": cutoff_ms,
        })
        for s in dev_segs:
            keep = s.timestamps_ms >= cutoff_ms
            if np.any(keep):
                idx = np.flatnonzero(keep)
                eval_segments.append(
                    ContiguousSegment(dev, s.timestamps_ms[idx], s.values[idx])
                )
    return eval_segments, baselines, manifest


def build_segment_inputs(
    segments: list[ContiguousSegment],
    baselines: dict[str, float],
    normalization: tuple[np.ndarray, np.ndarray, np.ndarray],
    window: int,
) -> list[dict[str, Any]]:
    """Build contiguous per-segment window tensors [L, 3, 5, W] along the minute grid."""
    items: list[dict[str, Any]] = []
    for seg in segments:
        if seg.device_id not in baselines:
            raise ValueError(f"{seg.device_id}: missing T_base calibration")
        if len(seg.values) < 2:
            continue
        length = len(seg.values) - 1
        feat = input_features(seg.values, baselines[seg.device_id])
        indices = np.arange(length, dtype=np.int64)
        x_seg = cpu_windows(feat, indices, *normalization, window)
        delta = (seg.values[:-1, 3] - seg.values[:-1, 0]).astype(np.float32)
        valid = np.isfinite(delta)
        items.append({
            "device_id": seg.device_id,
            "timestamps_ms": seg.timestamps_ms[:-1],
            "x": torch.from_numpy(x_seg),
            "y": np.where(valid, delta, 0.0).astype(np.float32),
            "valid": valid,
        })
    return items


def build_sequence_chunks(
    segment_items: list[dict[str, Any]],
    code: DeltaOutputCode,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition contiguous segments into fixed-length sequence chunks without crossing boundaries."""
    x_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    sp_list: list[torch.Tensor] = []
    m_list: list[torch.Tensor] = []

    for item in segment_items:
        x_seg: torch.Tensor = item["x"]
        y_np: np.ndarray = item["y"]
        valid_np: np.ndarray = item["valid"]
        length = len(y_np)
        if length == 0 or not np.any(valid_np):
            continue

        sp_np = np.zeros((length, code.n_outputs), dtype=np.float32)
        if np.any(valid_np):
            sp_np[valid_np] = code.targets(y_np[valid_np, None]).astype(np.float32)

        y_t = torch.from_numpy(y_np)
        sp_t = torch.from_numpy(sp_np)
        m_t = torch.from_numpy(valid_np)

        if length < seq_len:
            pad_n = seq_len - length
            x_pad = torch.cat([x_seg, torch.zeros((pad_n, *x_seg.shape[1:]), dtype=x_seg.dtype)], dim=0)
            y_pad = torch.cat([y_t, torch.zeros(pad_n, dtype=y_t.dtype)], dim=0)
            sp_pad = torch.cat([sp_t, torch.zeros((pad_n, sp_t.shape[1]), dtype=sp_t.dtype)], dim=0)
            m_pad = torch.cat([m_t, torch.zeros(pad_n, dtype=torch.bool)], dim=0)
            x_list.append(x_pad)
            y_list.append(y_pad)
            sp_list.append(sp_pad)
            m_list.append(m_pad)
            continue

        start = 0
        while start + seq_len <= length:
            end = start + seq_len
            x_list.append(x_seg[start:end])
            y_list.append(y_t[start:end])
            sp_list.append(sp_t[start:end])
            m_list.append(m_t[start:end])
            start = end

        if start < length:
            tail_start = length - seq_len
            m_tail = m_t[tail_start:length].clone()
            m_tail[: start - tail_start] = False
            x_list.append(x_seg[tail_start:length])
            y_list.append(y_t[tail_start:length])
            sp_list.append(sp_t[tail_start:length])
            m_list.append(m_tail)

    return (
        torch.stack(x_list, dim=0),
        torch.stack(y_list, dim=0),
        torch.stack(sp_list, dim=0),
        torch.stack(m_list, dim=0),
    )


@torch.no_grad()
def predict_segments_torch(
    model: EndToEndHybridV2,
    segment_items: list[dict[str, Any]],
    chunk_size: int = 1024,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Predict segment-by-segment in chunks, preserving hidden state within each contiguous segment."""
    model.eval()
    preds: list[np.ndarray] = []
    min_pot = 0
    max_pot = 0
    within_16bit = True
    h_rates: list[float] = []

    for item in segment_items:
        x_seg: torch.Tensor = item["x"]
        valid: np.ndarray = item["valid"]
        h_state: torch.Tensor | None = None
        seg_preds: list[np.ndarray] = []
        for chunk in x_seg.split(chunk_size, dim=0):
            _, pred_c, _, h_state, st = model.forward_seq_state(chunk.unsqueeze(0), hidden_state=h_state)
            seg_preds.append(pred_c[0, :, 0].cpu().numpy())
            min_pot = min(min_pot, int(st["min_potential"]))
            max_pot = max(max_pot, int(st["max_potential"]))
            within_16bit = within_16bit and bool(st["within_16bit_potential"])
            if "hidden_spike_rate" in st:
                h_rates.append(float(st["hidden_spike_rate"]))
        seg_pred = np.concatenate(seg_preds)
        preds.append(seg_pred[valid])

    return np.concatenate(preds), {
        "min_potential": min_pot,
        "max_potential": max_pot,
        "within_16bit_potential": within_16bit,
        "hidden_spike_rate": float(np.mean(h_rates)) if h_rates else 0.0,
    }


@torch.no_grad()
def evaluate_exported_run_on_segments(
    run_dir: Path,
    segment_items: list[dict[str, Any]],
    *,
    chunk_size: int = 1024,
    threads: int = 3,
    knp_backend: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a saved export (A, B, or C) on contiguous segments with ONNX + NumPy + PyTorch parity."""
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    code = DeltaOutputCode.from_dict(json.loads((run_dir / "output_code.json").read_text(encoding="utf-8")))
    host, _ = load_hybrid_bundle(run_dir, code)
    host.eval()
    spec = ah.load_altai_spec(run_dir / "altai_spec.npz")
    layers = altai_layers_from_spec(spec)
    with np.load(run_dir / "hybrid_host_meta.npz", allow_pickle=False) as archive:
        dec_weights = archive["dec_weights"].astype(np.float64)

    thresholds = np.asarray(run["host_spike_thresholds"], dtype=np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(run_dir / "hybrid_host.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )

    host_mismatches = 0
    max_host_mismatch_error = 0.0
    torch_vs_numpy_mismatches = 0
    torch_chunked_vs_numpy_mismatches = 0
    onnx_vs_torch_e2e_mismatches = 0
    knp_vs_numpy_mismatches = 0 if knp_backend is not None else None

    min_pot = 0
    max_pot = 0
    within_16bit = True
    total_syn_ops = 0
    total_steps = 0

    y_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    dev_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    seg_id_parts: list[np.ndarray] = []

    for seg_idx, item in enumerate(segment_items):
        x_seg: torch.Tensor = item["x"]
        y_seg: np.ndarray = item["y"]
        valid: np.ndarray = item["valid"]
        ts_seg: np.ndarray = item["timestamps_ms"]

        onnx_bits_parts: list[np.ndarray] = []
        torch_bits_parts: list[np.ndarray] = []
        for batch in x_seg.split(chunk_size, dim=0):
            onnx_raw = session.run(["host_features"], {"window_inputs": batch.numpy()})[0]
            torch_raw = host.encode_host_raw(batch).numpy()
            onnx_bits = onnx_raw[..., None] >= thresholds
            torch_bits = torch_raw[..., None] >= thresholds
            diff = onnx_bits != torch_bits
            host_mismatches += int(np.count_nonzero(diff))
            if diff.any():
                max_host_mismatch_error = max(
                    max_host_mismatch_error,
                    float(np.max(np.abs(onnx_raw - torch_raw)[diff.any(axis=-1)])),
                )
            onnx_bits_parts.append(onnx_bits.reshape(len(batch), -1).astype(np.uint8))
            torch_bits_parts.append(torch_bits.reshape(len(batch), -1).astype(np.uint8))

        onnx_spikes = np.concatenate(onnx_bits_parts, axis=0)
        torch_spikes = np.concatenate(torch_bits_parts, axis=0)

        sim_sp, sim_stats = ah.simulate_altai_network(spec, onnx_spikes)
        pt_full_sp, pt_full_stats = forward_altai_layers(layers, onnx_spikes)
        pt_chunk_sp, pt_chunk_stats = forward_altai_layers(layers, onnx_spikes, chunk_size=chunk_size)
        pt_e2e_sp, _ = forward_altai_layers(layers, torch_spikes)

        torch_vs_numpy_mismatches += int(np.count_nonzero(pt_full_sp != sim_sp))
        torch_chunked_vs_numpy_mismatches += int(np.count_nonzero(pt_chunk_sp != sim_sp))
        onnx_vs_torch_e2e_mismatches += int(np.count_nonzero(pt_e2e_sp != sim_sp))

        min_pot = min(min_pot, int(sim_stats["min_potential"]), int(pt_full_stats["min_potential"]))
        max_pot = max(max_pot, int(sim_stats["max_potential"]), int(pt_full_stats["max_potential"]))
        within_16bit = (
            within_16bit
            and bool(sim_stats["within_16bit_potential"])
            and bool(pt_full_stats["within_16bit_potential"])
            and bool(pt_chunk_stats["within_16bit_potential"])
        )
        total_syn_ops += int(sim_stats["total_synaptic_ops"])
        total_steps += len(onnx_spikes)

        if knp_backend is not None:
            knp_sp = ah.run_knp_altai_network(spec, onnx_spikes, str(knp_backend.resolve()))
            knp_vs_numpy_mismatches += int(np.count_nonzero(knp_sp != sim_sp))

        pred_seg = (sim_sp @ dec_weights).astype(np.float64)
        y_parts.append(y_seg[valid].astype(np.float64))
        pred_parts.append(pred_seg[valid])
        n_v = int(np.count_nonzero(valid))
        dev_parts.append(np.full(n_v, item["device_id"], dtype=object))
        ts_parts.append(ts_seg[valid])
        seg_id_parts.append(np.full(n_v, seg_idx, dtype=np.int64))

    y_true = np.concatenate(y_parts)
    y_pred = np.concatenate(pred_parts)
    devices = np.concatenate(dev_parts)
    timestamps_ms = np.concatenate(ts_parts)
    segment_ids = np.concatenate(seg_id_parts)

    return {
        "n_pairs": int(len(y_true)),
        "metrics": score(y_true, y_pred),
        "persistence": score(y_true, np.zeros_like(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
        "devices": devices,
        "timestamps_ms": timestamps_ms,
        "segment_ids": segment_ids,
        "sim_stats": {
            "min_potential": min_pot,
            "max_potential": max_pot,
            "within_16bit_potential": within_16bit,
            "total_synaptic_ops": total_syn_ops,
            "avg_synaptic_ops_per_sample": total_syn_ops / max(total_steps, 1),
        },
        "parity": {
            "onnx_vs_torch_host_mismatched_spikes": host_mismatches,
            "onnx_vs_torch_max_activation_error_at_mismatches": max_host_mismatch_error,
            "onnx_vs_torch_end_to_end_mismatched_spikes": onnx_vs_torch_e2e_mismatches,
            "torch_vs_numpy_mismatched_spikes": torch_vs_numpy_mismatches,
            "torch_chunked_vs_numpy_mismatched_spikes": torch_chunked_vs_numpy_mismatches,
            "knp_vs_numpy_mismatched_spikes": knp_vs_numpy_mismatches,
        },
    }


def paired_cluster_bootstrap_mae_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap 95% CI for MAE(pred_a) - MAE(pred_b)."""
    abs_a = np.abs(pred_a - y_true)
    abs_b = np.abs(pred_b - y_true)
    point_diff = float(np.mean(abs_a) - np.mean(abs_b))

    _, inv = np.unique(cluster_ids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    sums_a = np.bincount(inv, weights=abs_a, minlength=n_clusters).astype(np.float64)
    sums_b = np.bincount(inv, weights=abs_b, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    tot_n = counts[idx].sum(axis=1)
    boot_diffs = (sums_a[idx].sum(axis=1) - sums_b[idx].sum(axis=1)) / tot_n
    ci_low, ci_high = np.quantile(boot_diffs, [0.025, 0.975])
    return {
        "diff_mean": point_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "boot_std": float(np.std(boot_diffs, ddof=1)),
        "p_diff_lt_0": float(np.mean(boot_diffs < 0.0)),
        "n_clusters": n_clusters,
        "n_boot": int(n_boot),
    }


def make_time_block_ids(
    timestamps_ms: np.ndarray,
    segment_ids: np.ndarray | None = None,
    *,
    block_minutes: int = 360,
) -> np.ndarray:
    """Group timestamps into contiguous non-overlapping temporal blocks (optionally per segment)."""
    block_idx = timestamps_ms // (int(block_minutes) * MINUTE_MS)
    if segment_ids is None:
        return block_idx
    rel_block = block_idx - int(block_idx.min())
    span = int(rel_block.max()) + 1
    return segment_ids * span + rel_block


def train_variant(
    *,
    data_dir: Path,
    output_dir: Path,
    variant_name: str,
    hidden_do_not_save: bool,
    hidden_size: int = 16,
    window: int = 16,
    f_m: int = 12,
    seq_len: int = 64,
    seq_batch_size: int = 16,
    epochs: int = 3,
    qat_epochs: int = 4,
    threads: int = 3,
    seed: int = 42,
    pos_balance: float = 1.5,
    hidden_lr_qat: float = 0.015,
    knp_backend: Path | None = None,
) -> dict[str, Any]:
    """Train one 2-layer variant (B or C) and export + verify on val."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    train_raw = load_segments(data_dir / "train.parquet")
    baselines = fit_baselines(train_raw)
    normalization = fit_normalization(train_raw, baselines)

    train_segs = load_segments_with_timestamps(data_dir / "train.parquet")
    val_segs = load_segments_with_timestamps(data_dir / "val.parquet")

    train_items = build_segment_inputs(train_segs, baselines, normalization, window)
    val_items = build_segment_inputs(val_segs, baselines, normalization, window)

    y_train_valid = np.concatenate([it["y"][it["valid"]] for it in train_items])
    y_val_valid = np.concatenate([it["y"][it["valid"]] for it in val_items])
    code = DeltaOutputCode([TARGET], [TEMP_THRESHOLDS]).fit_values(y_train_valid[:, None])

    x_chunks, y_chunks, sp_chunks, mask_chunks = build_sequence_chunks(train_items, code, seq_len=seq_len)
    if int(mask_chunks.sum().item()) != len(y_train_valid):
        raise RuntimeError(f"Chunk coverage mismatch: {int(mask_chunks.sum().item())} != {len(y_train_valid)}")

    targets_valid = torch.tensor(y_train_valid, dtype=torch.float32)
    target_spikes_valid = torch.from_numpy(code.targets(y_train_valid[:, None])).float()
    mse_zero = targets_valid.square().mean().clamp_min(1e-6)
    pos_weight = (len(targets_valid) - target_spikes_valid.sum(0)) / target_spikes_valid.sum(0).clamp_min(1)
    pos_weight = pos_weight.pow(0.2).clamp(1.0, 4.0) * pos_balance

    # Re-seed right before model construction so B and C start from identical weights.
    torch.manual_seed(seed)
    model = EndToEndHybridV2(
        code,
        window=window,
        f_m=f_m,
        n_input_metrics=len(FEATURES),
        level_context=True,
        head_layers=2,
        hidden_size=hidden_size,
        hidden_do_not_save=hidden_do_not_save,
    )

    history: list[dict[str, Any]] = []
    best: tuple[float, int, dict[str, torch.Tensor]] | None = None

    for quantized, n_ep in ((False, epochs), (True, qat_epochs)):
        if quantized:
            if best is None:
                raise RuntimeError("No valid float checkpoint before QAT")
            model.load_state_dict(best[2])
            model.hidden_snn.calibrate_to_integer_scale(weight_cap=32.0, preserve_threshold=True)
            model.output_snn.calibrate_to_integer_scale(weight_cap=40.0)
            model.set_quantized(True, surrogate_k_qat=0.1)
            model.clamp_hardware_bounds()
        best = None
        optimizer = torch.optim.AdamW([
            {"params": model.host.parameters(), "lr": 0.0007 if quantized else 0.002},
            {"params": model.hidden_snn.parameters(), "lr": hidden_lr_qat if quantized else 0.003},
            {"params": model.output_snn.parameters(), "lr": 0.075 if quantized else 0.003},
            {"params": model.decoder.parameters(), "lr": 0.002},
        ])

        stage = "qat" if quantized else "float"
        for epoch in range(1, n_ep + 1):
            started = time.perf_counter()
            model.train()
            for idx in torch.randperm(len(x_chunks)).split(seq_batch_size):
                xb = x_chunks[idx]
                yb = y_chunks[idx]
                spb = sp_chunks[idx]
                mb = mask_chunks[idx].float()
                n_v = mb.sum().clamp_min(1.0)

                _, hard, logits, _ = model.forward_seq(xb)
                logits = logits / (24.0 if quantized else 1.0)
                soft = model.decoder(torch.sigmoid(4.0 * logits))

                hard_mse = ((hard[:, :, 0] - yb).square() * mb).sum() / n_v
                soft_mse = ((soft[:, :, 0] - yb).square() * mb).sum() / n_v
                bce_elem = F.binary_cross_entropy_with_logits(
                    4.0 * logits, spb, pos_weight=pos_weight, reduction="none"
                )
                bce = (bce_elem.mean(dim=-1) * mb).sum() / n_v
                loss = (hard_mse + 0.45 * soft_mse) / mse_zero + 0.10 * bce

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                model.clamp_hardware_bounds()

            val_pred, val_st = predict_segments_torch(model, val_items)
            scores = score(y_val_valid, val_pred)
            seconds = round(time.perf_counter() - started, 2)
            row = {
                "stage": stage,
                "epoch": epoch,
                **scores,
                "min_potential": int(val_st["min_potential"]),
                "max_potential": int(val_st["max_potential"]),
                "within_16bit_potential": bool(val_st["within_16bit_potential"]),
                "hidden_spike_rate": round(float(val_st["hidden_spike_rate"]), 6),
                "seconds": seconds,
            }
            history.append(row)
            rmse = scores["rmse_c"]
            if np.isfinite(rmse) and val_st["within_16bit_potential"] and (best is None or rmse < best[0]):
                best = (rmse, epoch, copy.deepcopy(model.state_dict()))
            print(
                f"[{variant_name}] {stage} {epoch} | MAE {scores['mae_c']:.5f} | RMSE {rmse:.5f} | "
                f"h_rate {val_st['hidden_spike_rate']:.4f} | pot [{val_st['min_potential']},{val_st['max_potential']}] | {seconds}s",
                flush=True,
            )
        if best is None:
            raise RuntimeError(f"{variant_name}: no finite hardware-valid checkpoint in {stage}")

    model.load_state_dict(best[2])
    model.eval()
    host = model.host
    spec = export_to_altai_spec(
        n_inputs=host.n_metrics * host.f_m * host.b_bits,
        output_layer=model.output_snn,
        hidden_layer=model.hidden_snn,
        hidden_pop_name="hidden",
    )
    d_scale, fill, level_scale = normalization
    dec_weights = model.decoder.export_weights()
    output_dir.mkdir(parents=True)
    onnx_path = save_hybrid_v2_bundle(output_dir, host, d_scale, fill, dec_weights)
    if onnx_path is None:
        raise RuntimeError("ONNX export failed")
    ah.save_altai_spec(spec, output_dir / "altai_spec.npz")
    write_json(output_dir / "output_code.json", code.to_dict())
    write_json(output_dir / "history.json", history)

    thresholds = torch.linspace(0.5 / host.b_bits, 1 - 0.5 / host.b_bits, host.b_bits) * host.alpha1
    write_json(output_dir / "run.json", {
        "branch": "m100_cpu_hybrid_v2_hidden",
        "variant": variant_name,
        "head_layers": 2,
        "hidden_size": hidden_size,
        "hidden_do_not_save": hidden_do_not_save,
        "stdp_enabled": False,
        "input_features": FEATURES,
        "target": TARGET,
        "horizon_minutes": 1,
        "cpu_t_base_c": baselines,
        "t_base_method": "train median per device",
        "window": window,
        "seq_len": seq_len,
        "seq_batch_size": seq_batch_size,
        "d_scale": d_scale.tolist(),
        "fill": fill.tolist(),
        "level_scale": level_scale.tolist(),
        "host_spike_thresholds": thresholds.tolist(),
        "seed": seed,
        "epochs": epochs,
        "qat_epochs": qat_epochs,
        "hidden_lr_qat": hidden_lr_qat,
        "threads": threads,
        "f_m": f_m,
        "train_pairs": len(y_train_valid),
        "pos_balance": pos_balance,
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "onnxruntime": ort.__version__,
        },
    })

    eval_val = evaluate_exported_run_on_segments(
        output_dir, val_items, chunk_size=1024, threads=threads, knp_backend=knp_backend
    )
    if eval_val["parity"]["torch_vs_numpy_mismatched_spikes"] != 0:
        raise RuntimeError(f"{variant_name}: PyTorch vs NumPy spike mismatch")
    if eval_val["parity"]["torch_chunked_vs_numpy_mismatched_spikes"] != 0:
        raise RuntimeError(f"{variant_name}: PyTorch chunked vs NumPy spike mismatch")
    if not eval_val["sim_stats"]["within_16bit_potential"]:
        raise RuntimeError(f"{variant_name}: 16-bit potential overflow")

    audit_static = ah.audit_altai_network(spec)
    write_json(output_dir / "altai_audit.json", {"static": audit_static, "val_sim": eval_val["sim_stats"]})
    val_metrics = {
        "variant": variant_name,
        "train_pairs": len(y_train_valid),
        "val_pairs": eval_val["n_pairs"],
        "best_qat_epoch": best[1],
        "model": eval_val["metrics"],
        "persistence": eval_val["persistence"],
        **eval_val["parity"],
    }
    write_json(output_dir / "val_metrics.json", val_metrics)
    print(f"[{variant_name}] Exported & verified on val:", val_metrics, flush=True)
    return val_metrics


def evaluate_all_variants(
    *,
    data_dir: Path,
    run_a: Path,
    run_b: Path,
    run_c: Path,
    output_dir: Path,
    threads: int = 3,
    n_boot: int = 10000,
    seed: int = 2026,
    knp_backend: Path | None = None,
) -> dict[str, Any]:
    """Evaluate A, B, C on val, test_time, and test_nodes (cal-v1) with paired bootstrap CIs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_a_meta = json.loads((run_a / "run.json").read_text(encoding="utf-8"))
    baselines_train = {k: float(v) for k, v in run_a_meta["cpu_t_base_c"].items()}
    normalization = tuple(np.asarray(run_a_meta[k], dtype=np.float32) for k in ("d_scale", "fill", "level_scale"))
    window = int(run_a_meta["window"])

    for label, rdir in (("B", run_b), ("C", run_c)):
        rm = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        if rm["cpu_t_base_c"] != run_a_meta["cpu_t_base_c"]:
            raise ValueError(f"{label}: train T_base mismatch with A")
        for key in ("d_scale", "fill", "level_scale", "host_spike_thresholds"):
            if not np.allclose(rm[key], run_a_meta[key], rtol=0, atol=1e-6):
                raise ValueError(f"{label}: preprocessing {key} mismatch with A")

    splits: dict[str, dict[str, Any]] = {}
    val_segs = load_segments_with_timestamps(data_dir / "val.parquet")
    splits["val"] = {
        "description": "14 train nodes, Apr 19-22 (epoch selection split)",
        "items": build_segment_inputs(val_segs, baselines_train, normalization, window),
        "calibration_manifest": None,
    }
    test_time_segs = load_segments_with_timestamps(data_dir / "test_time.parquet")
    splits["test_time"] = {
        "description": "14 train nodes, Apr 23-30 (held-out time, train T_base)",
        "items": build_segment_inputs(test_time_segs, baselines_train, normalization, window),
        "calibration_manifest": None,
    }
    raw_test_nodes = load_segments_with_timestamps(data_dir / "test_nodes.parquet")
    test_nodes_segs, baselines_nodes, cal_manifest = calibrate_prefix_segments(raw_test_nodes)
    splits["test_nodes"] = {
        "description": "4 held-out nodes, Apr 23-30 (after 30-min prefix cal-v1)",
        "items": build_segment_inputs(test_nodes_segs, baselines_nodes, normalization, window),
        "calibration_manifest": cal_manifest,
    }

    runs = {"A": run_a, "B": run_b, "C": run_c}
    audits = {
        label: json.loads((rdir / "altai_audit.json").read_text(encoding="utf-8"))["static"]
        for label, rdir in runs.items()
    }

    report: dict[str, Any] = {"runs": {k: str(v) for k, v in runs.items()}, "audits": audits, "splits": {}}
    for split_name, split_info in splits.items():
        items = split_info["items"]
        res_by_model = {
            label: evaluate_exported_run_on_segments(
                rdir, items, chunk_size=1024, threads=threads, knp_backend=knp_backend
            )
            for label, rdir in runs.items()
        }

        # Verify identical pair alignment across A, B, C.
        ref = res_by_model["A"]
        for label in ("B", "C"):
            cur = res_by_model[label]
            if not np.array_equal(cur["y_true"], ref["y_true"]):
                raise RuntimeError(f"{split_name}: target mismatch between A and {label}")
            if not np.array_equal(cur["timestamps_ms"], ref["timestamps_ms"]):
                raise RuntimeError(f"{split_name}: timestamp mismatch between A and {label}")

        y_true = ref["y_true"]
        n_devs = len(set(ref["devices"].tolist()))
        seg_6h = make_time_block_ids(ref["timestamps_ms"], ref["segment_ids"], block_minutes=360)
        cal_6h = make_time_block_ids(ref["timestamps_ms"], None, block_minutes=360)

        comparisons = {}
        for comp_name, (m1, m2) in (("C_minus_A", ("C", "A")), ("C_minus_B", ("C", "B")), ("B_minus_A", ("B", "A"))):
            p1, p2 = res_by_model[m1]["y_pred"], res_by_model[m2]["y_pred"]
            comp: dict[str, Any] = {
                "block_seg_6h": paired_cluster_bootstrap_mae_diff(y_true, p1, p2, seg_6h, n_boot=n_boot, seed=seed),
                "block_wall_6h": paired_cluster_bootstrap_mae_diff(y_true, p1, p2, cal_6h, n_boot=n_boot, seed=seed + 1),
            }
            if n_devs >= 8:
                comp["by_device"] = paired_cluster_bootstrap_mae_diff(
                    y_true, p1, p2, ref["devices"], n_boot=n_boot, seed=seed + 2
                )
            comparisons[comp_name] = comp

        split_out: dict[str, Any] = {
            "description": split_info["description"],
            "n_pairs": ref["n_pairs"],
            "n_devices": n_devs,
            "persistence": ref["persistence"],
            "calibration_manifest": split_info["calibration_manifest"],
            "models": {
                label: {
                    "metrics": res["metrics"],
                    "sim_stats": res["sim_stats"],
                    "parity": res["parity"],
                }
                for label, res in res_by_model.items()
            },
            "mae_diff_ci95": comparisons,
        }
        report["splits"][split_name] = split_out

    write_json(output_dir / "comparison_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train-all", help="Train B and C from identical init/sequences and evaluate A/B/C")
    tr.add_argument("--data", type=Path, default=Path("data/m100_apr2022"))
    tr.add_argument("--run-a", type=Path, default=Path("runs/m100_cpu_hybrid_v2"))
    tr.add_argument("--output-b", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_reset"))
    tr.add_argument("--output-c", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_mem"))
    tr.add_argument("--eval-dir", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_eval"))
    tr.add_argument("--hidden-size", type=int, default=16)
    tr.add_argument("--window", type=int, default=16)
    tr.add_argument("--f-m", type=int, default=12)
    tr.add_argument("--seq-len", type=int, default=64)
    tr.add_argument("--seq-batch-size", type=int, default=16)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--qat-epochs", type=int, default=4)
    tr.add_argument("--threads", type=int, default=3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--pos-balance", type=float, default=1.5)
    tr.add_argument("--hidden-lr-qat", type=float, default=0.015)
    tr.add_argument("--n-boot", type=int, default=10000)
    tr.add_argument("--knp-backend", type=Path)

    ev = sub.add_parser("evaluate", help="Evaluate saved exports A, B, C on val, test_time, test_nodes")
    ev.add_argument("--data", type=Path, default=Path("data/m100_apr2022"))
    ev.add_argument("--run-a", type=Path, default=Path("runs/m100_cpu_hybrid_v2"))
    ev.add_argument("--run-b", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_reset"))
    ev.add_argument("--run-c", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_mem"))
    ev.add_argument("--eval-dir", type=Path, default=Path("runs/m100_cpu_hybrid_v2_hidden_eval"))
    ev.add_argument("--threads", type=int, default=3)
    ev.add_argument("--n-boot", type=int, default=10000)
    ev.add_argument("--knp-backend", type=Path)

    args = parser.parse_args()
    if args.command == "train-all":
        train_variant(
            data_dir=args.data,
            output_dir=args.output_b,
            variant_name="B_hidden_reset",
            hidden_do_not_save=True,
            hidden_size=args.hidden_size,
            window=args.window,
            f_m=args.f_m,
            seq_len=args.seq_len,
            seq_batch_size=args.seq_batch_size,
            epochs=args.epochs,
            qat_epochs=args.qat_epochs,
            threads=args.threads,
            seed=args.seed,
            pos_balance=args.pos_balance,
            hidden_lr_qat=args.hidden_lr_qat,
            knp_backend=args.knp_backend,
        )
        train_variant(
            data_dir=args.data,
            output_dir=args.output_c,
            variant_name="C_hidden_mem",
            hidden_do_not_save=False,
            hidden_size=args.hidden_size,
            window=args.window,
            f_m=args.f_m,
            seq_len=args.seq_len,
            seq_batch_size=args.seq_batch_size,
            epochs=args.epochs,
            qat_epochs=args.qat_epochs,
            threads=args.threads,
            seed=args.seed,
            pos_balance=args.pos_balance,
            hidden_lr_qat=args.hidden_lr_qat,
            knp_backend=args.knp_backend,
        )
        report = evaluate_all_variants(
            data_dir=args.data,
            run_a=args.run_a,
            run_b=args.output_b,
            run_c=args.output_c,
            output_dir=args.eval_dir,
            threads=args.threads,
            n_boot=args.n_boot,
            knp_backend=args.knp_backend,
        )
        print(json.dumps(report, indent=2), flush=True)
    else:
        report = evaluate_all_variants(
            data_dir=args.data,
            run_a=args.run_a,
            run_b=args.run_b,
            run_c=args.run_c,
            output_dir=args.eval_dir,
            threads=args.threads,
            n_boot=args.n_boot,
            knp_backend=args.knp_backend,
        )
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
