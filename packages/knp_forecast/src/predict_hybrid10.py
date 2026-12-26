"""Teacher-free inference on one continuous segment of 84-metric telemetry."""

import argparse
import json
import os
import sys
from pathlib import Path

import altai_hardware as ah
import numpy as np
from hybrid10 import infer
from native_classifier import DEFAULT_BACKEND, runtime_env
from telemetry_encoder import TelemetryEncoder


def predict(model, values, metrics):
    """Predict class of next-step temperature change. Reset only at segment start."""
    model = Path(model)
    encoder = TelemetryEncoder.from_dict(
        json.loads((model.parent / "ordinal/encoder.json").read_text())
    )
    if tuple(metrics) != tuple(c.name for c in encoder.codes):
        raise ValueError("input metrics must match encoder order")
    if values.ndim != 2 or values.shape[1] != len(metrics) or not len(values):
        raise ValueError("expected a nonempty time-by-metric matrix")
    spikes = np.zeros((len(values), encoder.n_inputs), np.uint8)
    for idx, row in enumerate(values):
        spikes[idx, encoder.encode(dict(zip(metrics, row.tolist())))] = 1
    mem = ah.load_altai_spec(model.parent / "memory.npz")
    graph = next(
        name
        for name in (
            "specialist.npz",
            "soft.npz",
            "global.npz",
            "onoff.npz",
            "tree.npz",
            "hybrid.npz",
        )
        if (model / name).is_file()
    )
    head = ah.load_altai_spec(model / graph)
    stream = ah.run_knp_altai_network(mem, spikes, backend_path=str(DEFAULT_BACKEND))
    delays = model.parent / "delays.npz"
    if delays.is_file():
        stream = ah.run_knp_altai_network(
            ah.load_altai_spec(delays), stream, backend_path=str(DEFAULT_BACKEND)
        )
    if (
        graph in ("global.npz", "tree.npz", "soft.npz", "specialist.npz")
        and (model / "expansion.npz").is_file()
    ):
        expansion = ah.load_altai_spec(model / "expansion.npz")
        hidden = ah.run_knp_altai_network(
            expansion, stream, backend_path=str(DEFAULT_BACKEND)
        )
        stream = np.column_stack([stream, hidden])
    return infer(head, stream)


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_HYBRID_ENV"):
        env["KNP_HYBRID_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="NPZ: values [T,84], metrics [84] unicode",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        pred = predict(args.model, data["values"], data["metrics"].tolist())
    np.savez_compressed(args.output, predicted_classes=pred)
