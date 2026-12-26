"""Freeze the fifth STDP epoch, then produce teacher-free KNP features."""

import argparse
import json
import os
import sys
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_hybrid10 import temporal_stop
from export_native_altai import quantize_head_weights
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND, runtime_env


def build(memory, weights):
    # Vary target rates within each 32-neuron receptive field bank.
    current = memory.astype(np.int32) @ weights
    q = np.tile([0.80, 0.90, 0.95, 0.98], 64)
    cuts = np.array(
        [int(np.quantile(x, p, method="higher")) + 1 for x, p in zip(current.T, q)]
    )
    pre, post = np.nonzero(weights)
    pop = ah.AltAIPopulationSpec("hidden", 256, 1, 1 - cuts)
    proj = ah.AltAIProjectionSpec(
        "expansion", "input", "hidden", pre, post, weights[pre, post]
    )
    return ah.AltAINetworkSpec(336, [pop], [proj], "hidden", 1), cuts


def diversity(h):
    rate = h.mean(0)
    centered = h.astype(float) - rate
    gram = centered.T @ centered
    return {
        "windows": len(h),
        "never_fired": int((rate == 0).sum()),
        "always_fired": int((rate == 1).sum()),
        "unique_traces": len(np.unique(np.packbits(h.T, axis=1), axis=0)),
        "mean_active": float(h.sum(1).mean()),
        "silent_windows": int((h.sum(1) == 0).sum()),
        "effective_dimension": float(
            gram.trace() ** 2 / max(float((gram**2).sum()), 1e-12)
        ),
    }


def export(source, out):
    with (
        np.load(out / "hidden/epoch5.npz") as z,
        np.load(out / "hidden/initial.npz") as a,
    ):
        w, _ = quantize_head_weights(z["weights"], head_mask=a["head_mask"])
    graph, cuts = build(load_data(source, "fit")[0], w)
    ah.save_altai_spec(graph, out / "expansion.npz")
    graph = ah.load_altai_spec(out / "expansion.npz")
    audit = ah.audit_altai_network(graph)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise ValueError("invalid hidden weights")
    stats = {}
    for split in ["fit", "cal", "val"] + (
        ["test"] if source.parent.name == "f60" else []
    ):
        mem, _ = load_data(source, split)
        if split == "val":
            mem = mem[: temporal_stop(source)]
        h = ah.run_knp_altai_network(graph, mem, backend_path=str(DEFAULT_BACKEND))
        np.testing.assert_array_equal(h, mem.astype(np.int32) @ w >= cuts)
        stats[split] = diversity(h)
        np.savez_compressed(out / f"{split}_hidden.npz", hidden=h)
        print(out, split, stats[split], flush=True)
    (out / "features.json").write_text(
        json.dumps(
            {"epoch": 5, "audit": audit, "mismatches": 0, "activity": stats}, indent=2
        )
    )


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_EXP_ENV"):
        env["KNP_EXP_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    export(args.source, args.out)
