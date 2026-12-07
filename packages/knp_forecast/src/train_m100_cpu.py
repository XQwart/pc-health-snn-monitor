"""Train a KNP AltAILIF network to predict next-minute CPU temperature on M100."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

import altai_hardware as ah
from output_code import DeltaOutputCode
from telemetry_encoder import MetricCode, TelemetryEncoder
from torch_altai import AltAILIFLayer, SurrogateSpike, export_to_altai_spec
from torch_losses import ZeroAnchorSpikeDecoder

FEATURES = ("cpu_temp_rel_c", "cpu_util_pct", "mem_used_pct")
TARGET = "cpu_temp_c"
TEMP_THRESHOLDS = (0.05, 0.10, 0.20, 0.40, 0.80, 1.60, 3.20)
MINUTE = np.timedelta64(1, "m")


def load_segments(path: Path) -> list[tuple[str, np.ndarray]]:
    """Keep encoders and targets within a contiguous series of a single device."""
    measurements = (TARGET, *FEATURES[1:], "target_cpu_temp_c")
    table = pq.read_table(path, columns=["device_id", "timestamp", *measurements])
    devices = table["device_id"].to_numpy()
    timestamps = np.asarray(
        [t.removesuffix("Z") for t in table["timestamp"].to_pylist()],
        dtype="datetime64[ns]",
    )
    if (
        not len(devices)
        or any(not device for device in devices)
        or np.any(np.isnat(timestamps))
    ):
        raise ValueError(f"{path}: missing devices or timestamps")
    order = np.lexsort((timestamps, devices))
    devices, timestamps = devices[order], timestamps[order]
    values = np.column_stack([table[c].to_numpy() for c in measurements])[order]
    same_device = devices[:-1] == devices[1:]
    elapsed = np.diff(timestamps)
    if np.any(same_device & (elapsed == np.timedelta64(0, "ns"))):
        raise ValueError(f"{path}: duplicate device timestamps")
    breaks = np.flatnonzero(~same_device | (elapsed != MINUTE)) + 1
    bounds = [0, *breaks, len(devices)]
    return [(str(devices[a]), values[a:b]) for a, b in zip(bounds, bounds[1:])]


def fit_baselines(segments: list[tuple[str, np.ndarray]]) -> dict[str, float]:
    temps: dict[str, list[np.ndarray]] = {}
    for device, values in segments:
        temps.setdefault(device, []).append(values[np.isfinite(values[:, 0]), 0])
    result = {}
    for device, parts in temps.items():
        temperatures = np.concatenate(parts)
        if not temperatures.size:
            raise ValueError(f"{device}: no training temperatures for T_base")
        result[device] = float(np.median(temperatures))
    return result


def input_features(values: np.ndarray, baseline: float) -> np.ndarray:
    return np.column_stack((values[:, 0] - baseline, values[:, 1:3]))


def fit_encoder(
    segments: list[tuple[str, np.ndarray]], baselines: dict[str, float]
) -> TelemetryEncoder:
    features = [
        dict(zip(FEATURES, input_features(values, baselines[device]).T))
        for device, values in segments
    ]
    fitted = TelemetryEncoder.fit(features, FEATURES, n_level_neurons=24)
    # Keep historical exports compatible: use the CPU grid only in this model.
    return TelemetryEncoder(
        [
            MetricCode(
                code.name,
                code.centers,
                TEMP_THRESHOLDS
                if code.name == FEATURES[0]
                else tuple(sorted(set(code.delta_thresholds))),
            )
            for code in fitted.codes
        ]
    )


def make_pairs(
    segments: list[tuple[str, np.ndarray]],
    baselines: dict[str, float],
    encoder: TelemetryEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    inputs, targets = [], []
    for device, values in segments:
        if device not in baselines:
            raise ValueError(
                f"{device}: supply a separate T_base calibration for an unseen device"
            )
        encoder.reset()
        features = input_features(values, baselines[device])
        spikes = np.zeros((len(values) - 1, encoder.n_inputs), dtype=np.uint8)
        for i, row in enumerate(features[:-1]):
            spikes[i, encoder.encode(dict(zip(FEATURES, row)))] = 1
        # Use the supplied unfilled target, not a possibly forward-filled next input.
        delta = values[:-1, 3] - values[:-1, 0]
        valid = np.isfinite(delta)
        inputs.append(spikes[valid])
        targets.append(delta[valid])
    encoder.reset()
    x, y = np.concatenate(inputs), np.concatenate(targets)
    if not y.size:
        raise ValueError("no valid next-minute CPU pairs")
    return x, y


class CpuSnn(nn.Module):
    """Two stateless AltAILIF populations with a skip projection and a zero-anchor decoder."""

    def __init__(self, n_inputs: int, code: DeltaOutputCode) -> None:
        super().__init__()
        self.hidden = AltAILIFLayer(
            n_inputs,
            32,
            threshold=1.0,
            leak_rev=False,
            do_not_save=True,
            quantize_weights=False,
            bias_init=0.9,
        )
        self.output = AltAILIFLayer(
            n_inputs + 32,
            code.n_outputs,
            threshold=1.0,
            leak_rev=False,
            do_not_save=True,
            quantize_weights=False,
            bias_init=0.8,
        )
        self.decoder = ZeroAnchorSpikeDecoder.from_output_code(code)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w, b, t = self.hidden.effective_params()
        hidden = SurrogateSpike.apply(F.linear(x, w, b - t), self.hidden.surrogate_k)
        w, b, t = self.output.effective_params()
        logits = F.linear(torch.cat((x, hidden), dim=1), w, b - t)
        spikes = SurrogateSpike.apply(logits, self.output.surrogate_k)
        return self.decoder(spikes).squeeze(1), logits, spikes

    def to_qat(self) -> None:
        for layer in (self.hidden, self.output):
            layer.calibrate_to_integer_scale(weight_cap=40.0)
            layer.quantize_weights = True
            layer.surrogate_k = 0.1


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = np.asarray(pred, dtype=np.float64) - y
    return {
        "mae_c": float(np.mean(np.abs(err))),
        "rmse_c": float(np.sqrt(np.mean(err**2))),
        "nonzero_forecast_share": float(np.mean(np.abs(pred) > 1e-6)),
    }


def write_json(path: Path, data: dict | list) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def train(args: argparse.Namespace) -> None:
    if min(args.epochs, args.qat_epochs, args.batch_size, args.threads) < 1:
        raise ValueError("epochs, qat-epochs, batch-size and threads must be positive")
    if not np.isfinite(args.pos_balance) or args.pos_balance <= 0:
        raise ValueError("pos-balance must be positive and finite")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    train_segments = load_segments(args.data / "train.parquet")
    val_segments = load_segments(args.data / "val.parquet")
    baselines = fit_baselines(train_segments)
    encoder = fit_encoder(train_segments, baselines)
    train_x, train_y = make_pairs(train_segments, baselines, encoder)
    val_x, val_y = make_pairs(val_segments, baselines, encoder)
    code = DeltaOutputCode([TARGET], [TEMP_THRESHOLDS]).fit_values(train_y[:, None])
    x, y = torch.from_numpy(train_x).float(), torch.from_numpy(train_y).float()
    x_val = torch.from_numpy(val_x).float()
    spike_targets = torch.from_numpy(code.targets(train_y[:, None])).float()
    scale = y.square().mean().clamp_min(1e-6)
    model = CpuSnn(encoder.n_inputs, code)
    history = []
    best_rmse, best_epoch, best_state = float("inf"), None, None

    for quantized, epochs, lr in [
        (False, args.epochs, 0.003),
        (True, args.qat_epochs, 0.08),
    ]:
        if quantized:
            if best_state is None:
                raise RuntimeError("no finite validation score before QAT")
            model.load_state_dict(best_state)
            model.to_qat()
            best_rmse, best_epoch, best_state = float("inf"), None, None
        optimizer = torch.optim.Adam(
            [
                {"params": [*model.hidden.parameters(), *model.output.parameters()]},
                {"params": model.decoder.parameters(), "lr": 0.002},
            ],
            lr=lr,
        )
        stage = "qat" if quantized else "float"
        for epoch in range(1, epochs + 1):
            model.train()
            for idx in torch.randperm(len(x)).split(args.batch_size):
                pred, logits, _ = model(x[idx])
                reg = (pred - y[idx]).square().mean() / scale
                aux = F.binary_cross_entropy_with_logits(
                    logits / (32.0 if quantized else 1.0),
                    spike_targets[idx],
                    pos_weight=logits.new_tensor(args.pos_balance),
                )
                loss = reg + 0.15 * aux
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                pred = torch.cat(
                    [model(batch)[0] for batch in x_val.split(args.batch_size)]
                ).numpy()
            metrics = score(val_y, pred)
            history.append({"stage": stage, "epoch": epoch, **metrics})
            print(
                f"{stage} {epoch:2d} | val MAE {metrics['mae_c']:.5f} | RMSE {metrics['rmse_c']:.5f}",
                flush=True,
            )
            if metrics["rmse_c"] < best_rmse:
                best_rmse, best_epoch = metrics["rmse_c"], epoch
                best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("no finite validation score after QAT")
    model.load_state_dict(best_state)
    model.eval()
    spec = export_to_altai_spec(
        n_inputs=encoder.n_inputs, output_layer=model.output, hidden_layer=model.hidden
    )
    sim, sim_stats = ah.simulate_altai_network(spec, val_x)
    audit = ah.audit_altai_network(spec)
    with torch.no_grad():
        torch_spikes = torch.cat(
            [model(batch)[2] for batch in x_val.split(args.batch_size)]
        ).numpy()
    if not np.array_equal(torch_spikes, sim):
        raise RuntimeError("exported NumPy spikes differ from quantized PyTorch")
    if not sim_stats["within_16bit_potential"]:
        raise RuntimeError("exported network exceeds the int16 membrane range")
    dec_weights = model.decoder.export_weights()
    knp_mismatches = None
    if args.knp_backend is not None:
        knp = ah.run_knp_altai_network(spec, val_x, str(args.knp_backend.resolve()))
        knp_mismatches = int(np.count_nonzero(knp != sim))
        if knp_mismatches:
            raise RuntimeError(
                f"KNP differs from NumPy: {knp_mismatches} mismatched spikes"
            )
    metrics = {
        "train_pairs": len(train_y),
        "val_pairs": len(val_y),
        "best_qat_epoch": best_epoch,
        "model": score(val_y, sim @ dec_weights),
        "persistence": score(val_y, np.zeros_like(val_y)),
        "knp_vs_numpy_mismatched_spikes": knp_mismatches,
        "torch_vs_numpy_mismatched_spikes": 0,
    }

    args.output.mkdir(parents=True)
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    np.savez_compressed(args.output / "decoder_weights.npz", dec_weights=dec_weights)
    write_json(args.output / "encoder.json", encoder.to_dict())
    write_json(args.output / "output_code.json", code.to_dict())
    write_json(
        args.output / "run.json",
        {
            "branch": "m100_cpu_altai",
            "input_features": FEATURES,
            "target": TARGET,
            "horizon_minutes": 1,
            "cpu_t_base_c": baselines,
            "t_base_method": "training median per device; calibrate separately for new devices",
            "normalization": "subtract cpu_t_base_c from cpu_temp_c; CPU and RAM remain in percent",
            "missing_input": "no spikes for that feature; its delta history is reset",
            "seed": args.seed,
            "epochs": args.epochs,
            "qat_epochs": args.qat_epochs,
            "batch_size": args.batch_size,
            "threads": args.threads,
            "pos_balance": args.pos_balance,
            "versions": {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
            },
        },
    )
    write_json(args.output / "history.json", history)
    write_json(
        args.output / "altai_audit.json", {"static": audit, "val_sim": sim_stats}
    )
    write_json(args.output / "val_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/m100_apr2022"),
        help="directory with train.parquet and val.parquet",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--qat-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--pos-balance", type=float, default=2.0)
    parser.add_argument("--knp-backend", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
