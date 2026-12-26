"""Verify the two readouts and raw telemetry path against saved predictions."""

import argparse
import json
import os
import sys
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_multitick import present
from forecast_data import load_split
from hybrid10 import TICKS
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND, runtime_env
from predict_hybrid10 import predict


def verify(out):
    fold = out.parent
    source = fold / "ordinal"
    graph = ah.load_altai_spec(out / "hybrid.npz")
    readouts = ah.AltAINetworkSpec(
        graph.n_inputs, [graph.populations[0]], [graph.projections[0]], "head", 1
    )
    ah.save_altai_spec(readouts, out / "branches.npz")
    run = json.loads((source / "run.json").read_text())
    checks = {}
    for split in ["val", "test"] if fold.name == "f60" else ["val"]:
        memory, _ = load_data(source, split)
        with np.load(out / f"{split}_predictions.npz") as z:
            n = len(z["y"])
            # All held-out votes and bits must be reproducible in the native graph.
            for start in range(0, n, 512):
                end = min(n, start + 512)
                x = present(memory[start:end], graph.n_inputs, TICKS)
                raw = ah.run_knp_altai_network(
                    readouts, x, backend_path=str(DEFAULT_BACKEND)
                )
                frames = raw.reshape(-1, TICKS + 1, 54)
                if frames[:, -1].any():
                    raise RuntimeError("reset tick emitted a spike")
                votes = frames[:, :TICKS, :50].reshape(-1, TICKS, 5, 10).sum((1, 3))
                np.testing.assert_array_equal(votes, z["votes"][start:end])
                np.testing.assert_array_equal(frames[:, 0, 50:], z["bits"][start:end])
            # Run a fresh segment end-to-end, without any saved memory or labels.
            data = load_split(
                Path("data/train_test_20-03"), "train" if split == "val" else "test"
            )
            begin = run["split_rows"][split][0]
            length = min(n, 128)
            predictions = predict(
                out, data.values[begin : begin + length], data.metrics
            )
            np.testing.assert_array_equal(predictions, z["hybrid"][:length])
            checks[split] = {
                "checked_head_windows": n,
                "raw_telemetry_windows": length,
                "mismatches": 0,
                "reset_spikes": 0,
            }
    (out / "verification.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_HYBRID_ENV"):
        env["KNP_HYBRID_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    verify(p.parse_args().model)
