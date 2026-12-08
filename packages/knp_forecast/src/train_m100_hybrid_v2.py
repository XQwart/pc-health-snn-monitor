"""Train the v2 host CNN, AltAILIF core and decoder for next-minute CPU delta."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import torch
from torch.nn import functional as F

import altai_hardware as ah
from hybrid_model import load_hybrid_bundle, save_hybrid_v2_bundle
from m100_hybrid_inputs import cpu_windows
from output_code import DeltaOutputCode
from torch_altai import altai_layers_from_spec, export_to_altai_spec
from train_m100_cpu import (
    FEATURES, TARGET, TEMP_THRESHOLDS, fit_baselines, input_features, load_segments, score, write_json,
)
from train_torch_altai import EndToEndHybridV2


def fit_normalization(segments, baselines):
    features = [input_features(rows, baselines[device]) for device, rows in segments]
    values = np.concatenate(features)
    deltas = np.concatenate([np.diff(x, axis=0) for x in features])
    return tuple(np.asarray(x, dtype=np.float32) for x in (
        np.maximum(np.nanquantile(np.abs(deltas), 0.9, axis=0), 1e-3),
        np.nanmedian(values, axis=0),
        np.maximum(np.nanquantile(np.abs(values), 0.9, axis=0), 1.0),
    ))


def make_dataset(segments, baselines, normalization, window):
    parts = []
    for device, rows in segments:
        delta = rows[:-1, 3] - rows[:-1, 0]
        valid = np.flatnonzero(np.isfinite(delta))
        if valid.size:
            parts.append((device, rows, valid, delta[valid]))
    if not parts:
        raise ValueError("No valid minute pairs")
    x = np.empty((sum(len(part[2]) for part in parts), len(FEATURES), 5, window), np.float32)
    y = np.concatenate([part[3] for part in parts])
    start = 0
    for device, rows, valid, _ in parts:
        values = input_features(rows, baselines[device])
        x[start : start + len(valid)] = cpu_windows(values, valid, *normalization, window)
        start += len(valid)
    return torch.from_numpy(x), y


@torch.no_grad()
def predict(model, x, batch_size):
    model.eval()
    return torch.cat([model.forward_seq(batch.unsqueeze(1))[1][:, 0, 0]
                      for batch in x.split(batch_size)]).numpy()


@torch.no_grad()
def export(args, model, code, baselines, normalization, x_val, y_val, best_epoch, history, n_train):
    model.eval()
    host = model.host
    spec = export_to_altai_spec(
        n_inputs=host.n_metrics * host.f_m * host.b_bits, output_layer=model.output_snn,
    )
    d_scale, fill, level_scale = normalization
    dec_weights = model.decoder.export_weights()
    args.output.mkdir(parents=True)
    onnx_path = save_hybrid_v2_bundle(args.output, host, d_scale, fill, dec_weights)
    if onnx_path is None:
        raise RuntimeError("The hybrid v2 export requires the host ONNX model")
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    write_json(args.output / "output_code.json", code.to_dict())
    write_json(args.output / "history.json", history)

    thresholds = torch.linspace(0.5 / host.b_bits, 1 - 0.5 / host.b_bits, host.b_bits) * host.alpha1
    write_json(args.output / "run.json", {
        "branch": "m100_cpu_hybrid_v2", "input_features": FEATURES, "target": TARGET,
        "horizon_minutes": 1, "cpu_t_base_c": baselines, "t_base_method": "train median per device",
        "window": args.window, "d_scale": d_scale.tolist(), "fill": fill.tolist(),
        "level_scale": level_scale.tolist(), "host_spike_thresholds": thresholds.tolist(),
        "seed": args.seed, "epochs": args.epochs, "qat_epochs": args.qat_epochs,
        "batch_size": args.batch_size, "threads": args.threads, "f_m": args.f_m, "train_pairs": n_train,
        "pos_balance": args.pos_balance, "versions": {
            "torch": torch.__version__, "numpy": np.__version__, "pyarrow": pa.__version__,
            "onnxruntime": ort.__version__,
        },
    })

    verify_export(
        args.output, host, model.output_snn, spec, dec_weights, thresholds.numpy(),
        x_val, y_val, n_train, best_epoch, args.batch_size, args.threads, args.knp_backend,
    )


@torch.no_grad()
def verify_export(
    output, host, torch_core, spec, dec_weights, thresholds,
    x_val, y_val, n_train, best_epoch, batch_size, threads, knp_backend,
):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(output / "hybrid_host.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    arrays = []
    host_mismatches = 0
    max_host_mismatch_error = 0.0
    pt_spikes_same_inputs = []
    pt_spikes_end_to_end = []
    for batch in x_val.split(batch_size):
        onnx_raw = session.run(["host_features"], {"window_inputs": batch.numpy()})[0]
        torch_raw = host.encode_host_raw(batch).numpy()
        onnx_bits = onnx_raw[..., None] >= thresholds
        torch_bits = torch_raw[..., None] >= thresholds
        diff = onnx_bits != torch_bits
        host_mismatches += int(np.count_nonzero(diff))
        if diff.any():
            max_host_mismatch_error = max(
                max_host_mismatch_error, float(np.max(np.abs(onnx_raw - torch_raw)[diff.any(axis=-1)])),
            )
        encoded = onnx_bits.reshape(len(batch), -1)
        arrays.append(encoded)
        # Compare the native cores on exactly the same ONNX input spikes.
        pt_spikes_same_inputs.append(torch_core(torch.from_numpy(encoded).float().unsqueeze(1))[0][:, 0].numpy())
        pt_encoded = torch_bits.reshape(len(batch), -1)
        pt_spikes_end_to_end.append(
            torch_core(torch.from_numpy(pt_encoded).float().unsqueeze(1))[0][:, 0].numpy()
        )
    host_inputs = np.concatenate(arrays)
    sim, stats = ah.simulate_altai_network(spec, host_inputs)
    torch_mismatches = int(np.count_nonzero(sim != np.concatenate(pt_spikes_same_inputs)))
    if torch_mismatches or not stats["within_16bit_potential"]:
        raise RuntimeError(f"Export parity failed: {torch_mismatches} mismatching output spikes, {stats}")

    metrics = {
        "train_pairs": n_train, "val_pairs": len(y_val), "best_qat_epoch": best_epoch,
        "model": score(y_val, sim @ dec_weights), "persistence": score(y_val, np.zeros_like(y_val)),
        "onnx_vs_torch_host_mismatched_spikes": host_mismatches,
        "onnx_vs_torch_max_activation_error_at_mismatches": max_host_mismatch_error,
        "onnx_vs_torch_end_to_end_mismatched_spikes": int(
            np.count_nonzero(sim != np.concatenate(pt_spikes_end_to_end))
        ),
        "torch_vs_numpy_mismatched_spikes": torch_mismatches,
        "knp_vs_numpy_mismatched_spikes": None,
    }
    write_json(output / "altai_audit.json", {"static": ah.audit_altai_network(spec), "val_sim": stats})
    write_json(output / "val_metrics.json", metrics)
    if knp_backend is not None:
        print(f"Saved {output}. Checking {len(y_val)} validation samples in KNP…", flush=True)
        knp = ah.run_knp_altai_network(spec, host_inputs, str(knp_backend.resolve()))
        metrics["knp_vs_numpy_mismatched_spikes"] = int(np.count_nonzero(knp != sim))
        write_json(output / "val_metrics.json", metrics)
        if metrics["knp_vs_numpy_mismatched_spikes"]:
            raise RuntimeError("KNP validation spikes differ from NumPy")
    print(metrics, flush=True)


def verify_saved(args):
    output = args.verify_run
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if run["branch"] != "m100_cpu_hybrid_v2":
        raise ValueError(f"{output}: expected an M100 CPU hybrid v2 export")
    torch.set_num_threads(run["threads"])
    normalization = tuple(np.asarray(run[key], dtype=np.float32) for key in ("d_scale", "fill", "level_scale"))
    x_val, y_val = make_dataset(
        load_segments(args.data / "val.parquet"), run["cpu_t_base_c"], normalization, run["window"],
    )
    n_train = run.get("train_pairs")
    if n_train is None:
        n_train = sum(
            int(np.count_nonzero(np.isfinite(rows[:-1, 3] - rows[:-1, 0])))
            for _, rows in load_segments(args.data / "train.parquet")
        )
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    best_epoch = min((row for row in history if row["stage"] == "qat"), key=lambda row: row["rmse_c"])["epoch"]
    code = DeltaOutputCode.from_dict(json.loads((output / "output_code.json").read_text(encoding="utf-8")))
    host, _ = load_hybrid_bundle(output, code)
    spec = ah.load_altai_spec(output / "altai_spec.npz")
    torch_core = altai_layers_from_spec(spec)["output"]
    with np.load(output / "hybrid_host_meta.npz", allow_pickle=False) as archive:
        dec_weights = archive["dec_weights"]
    verify_export(
        output, host, torch_core, spec, dec_weights, np.asarray(run["host_spike_thresholds"], np.float32),
        x_val, y_val, n_train, best_epoch, run["batch_size"], run["threads"], args.knp_backend,
    )


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    train_segments = load_segments(args.data / "train.parquet")
    val_segments = load_segments(args.data / "val.parquet")
    baselines = fit_baselines(train_segments)
    normalization = fit_normalization(train_segments, baselines)
    x_train, y_train = make_dataset(train_segments, baselines, normalization, args.window)
    x_val, y_val = make_dataset(val_segments, baselines, normalization, args.window)
    code = DeltaOutputCode([TARGET], [TEMP_THRESHOLDS]).fit_values(y_train[:, None])
    targets = torch.tensor(y_train, dtype=torch.float32)
    target_spikes = torch.from_numpy(code.targets(y_train[:, None])).float()
    mse_zero = targets.square().mean().clamp_min(1e-6)
    pos_weight = ((len(targets) - target_spikes.sum(0)) / target_spikes.sum(0).clamp_min(1))
    pos_weight = pos_weight.pow(0.2).clamp(1.0, 4.0) * args.pos_balance

    model = EndToEndHybridV2(
        code, window=args.window, f_m=args.f_m, n_input_metrics=len(FEATURES), level_context=True,
    )
    history = []
    best = None
    for quantized, epochs in ((False, args.epochs), (True, args.qat_epochs)):
        if quantized:
            model.load_state_dict(best[2])
            model.output_snn.calibrate_to_integer_scale(weight_cap=40.0)
            model.set_quantized(True, surrogate_k_qat=0.1)
        best = None
        optimizer = torch.optim.AdamW([
            {"params": model.host.parameters(), "lr": 0.0007 if quantized else 0.002},
            {"params": model.output_snn.parameters(), "lr": 0.075 if quantized else 0.003},
            {"params": model.decoder.parameters(), "lr": 0.002},
        ])
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            model.train()
            for idx in torch.randperm(len(x_train)).split(args.batch_size):
                _, hard, logits, _ = model.forward_seq(x_train[idx].unsqueeze(1))
                logits = logits[:, 0] / (24.0 if quantized else 1.0)
                soft = model.decoder(torch.sigmoid(4 * logits))[:, 0]
                y = targets[idx]
                loss = (
                    (hard[:, 0, 0] - y).square().mean()
                    + 0.45 * (soft - y).square().mean()
                ) / mse_zero
                loss = loss + 0.10 * F.binary_cross_entropy_with_logits(
                    4 * logits, target_spikes[idx], pos_weight=pos_weight,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                model.clamp_hardware_bounds()
            scores = score(y_val, predict(model, x_val, args.batch_size))
            stage = "qat" if quantized else "float"
            seconds = round(time.perf_counter() - started, 2)
            history.append({"stage": stage, "epoch": epoch, **scores, "seconds": seconds})
            rmse = scores["rmse_c"]
            if np.isfinite(rmse) and (best is None or rmse < best[0]):
                best = (rmse, epoch, copy.deepcopy(model.state_dict()))
            print(f"{stage} {epoch} | MAE {scores['mae_c']:.5f} | RMSE {rmse:.5f} | {seconds}s", flush=True)
        if best is None:
            raise RuntimeError(f"No finite validation score in {stage}")
    model.load_state_dict(best[2])
    export(args, model, code, baselines, normalization, x_val, y_val, best[1], history, len(y_train))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--output", type=Path, help="train into a new directory")
    operation.add_argument("--verify-run", type=Path, help="validate an existing export without retraining")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--f-m", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--qat-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-balance", type=float, default=1.5)
    parser.add_argument("--knp-backend", type=Path)
    args = parser.parse_args()
    if args.verify_run is not None:
        verify_saved(args)
        return
    if min(args.epochs, args.qat_epochs, args.batch_size, args.threads, args.f_m) < 1:
        parser.error("epoch counts, batch size, threads and f-m must be positive")
    if args.window < 15 or not np.isfinite(args.pos_balance) or args.pos_balance <= 0:
        parser.error("window must be at least 15 and pos-balance must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
