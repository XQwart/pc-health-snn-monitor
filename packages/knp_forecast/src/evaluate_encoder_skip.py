"""Calibrate sparse bypasses on cal, then replay each held-out split from telemetry."""

import argparse
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from encoder_skip import BASE, encode, encoder, inputs
from evaluate_competitive256 import graph_spec, votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import calibrate
from forecast_data import load_split
from hybrid10 import TICKS, infer
from native_classifier import DEFAULT_BACKEND
from run_soft_joint import quantized
from specialist_wta import frozen


def calibrate_head(out, x, y):
    scores = []
    for epoch in range(1, 6):
        w = quantized(out / "global", epoch)
        t = calibrate(x, w, y, TICKS)
        score = summary(votes(x, w, t).argmax(1), y)["macro_f1"]
        if not scores or score > max(scores):
            selected = (epoch, w, t)
        scores.append(score)
    epoch, w, t = selected
    graph = graph_spec(w, t)
    audit = ah.audit_altai_network(graph)
    if (
        not audit["within_4_unique_weights"]
        or not audit["within_8bit_weights"]
        or audit["bias_out_of_range_neurons"]
        or any(p["max_fanin_per_neuron"] > 512 for p in audit["populations"].values())
    ):
        raise ValueError("invalid graph")
    for key in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
    ah.save_altai_spec(graph, out / "global.npz")
    retuned = calibrate(x[:, :592], w[:592], y, TICKS)
    np.savez_compressed(
        out / "parameters.npz", weights=w, thresholds=t, retuned=retuned
    )
    dump(
        out / "model.json",
        {
            "selected_epoch": epoch,
            "cal_macro": scores,
            "audit": audit,
            "direct_nonzero": int(np.count_nonzero(w[592:])),
            "physical_altai_checked": False,
        },
    )
    return w, t, retuned


def replay(out, values, metrics):
    fold = out.parent.name
    base = BASE / fold / out.name
    enc = encoder(fold)
    spikes = encode(enc, slice(None), values, metrics)

    def forward(path, stream):
        return ah.run_knp_altai_network(
            ah.load_altai_spec(path), stream, backend_path=str(DEFAULT_BACKEND)
        )

    m = forward(base.parent / "memory.npz", spikes)
    h = forward(base / "expansion.npz", m)
    x = np.column_stack([m, h, spikes[:, np.load(out / "lines.npy")]])
    return x, infer(ah.load_altai_spec(out / "global.npz"), x)


def evaluate(raw_dir, root, r):
    out = root / r
    lines = np.load(out / "lines.npy")
    train = load_split(raw_dir, "train")
    cal, y, _ = inputs(train, r, "cal", lines)
    w, t, retuned = calibrate_head(out, cal, y)
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        raw = train if split == "val" else load_split(raw_dir, split)
        x, y, ts = inputs(raw, r, split, lines)
        name = f"{split}_predictions.npz"
        with np.load(BASE / r / name) as old:
            np.testing.assert_array_equal(old["timestamps"], ts)
            np.testing.assert_array_equal(old["y"], y)
            baseline = votes(x[:, :592], *frozen(r))
            np.testing.assert_array_equal(old["votes"], baseline)
            np.testing.assert_array_equal(old["global_wta"], baseline.argmax(1))
        v = votes(x, w, t)
        start = np.searchsorted(raw.timestamps, ts[0])
        actual, pred = replay(out, raw.values[start : start + len(y)], raw.metrics)
        np.testing.assert_array_equal(actual, x)
        np.testing.assert_array_equal(pred, v.argmax(1))
        np.savez_compressed(
            out / name,
            timestamps=ts,
            y=y,
            base=baseline.argmax(1),
            skip=pred,
            baseline_votes=baseline,
            votes=v,
            off=votes(x[:, :592], w[:592], t).argmax(1),
            retuned=votes(x[:, :592], w[:592], retuned).argmax(1),
        )
        print(r, split, summary(pred, y)["macro_f1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    args = p.parse_args()
    evaluate(args.raw, args.output, args.run)
