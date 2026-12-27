"""Calibrate on April 16–18. Freeze a standalone KNP readout before opening validation."""

import argparse
import json
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_competitive256 import votes
from evaluate_hybrid10 import summary
from evaluate_multitick import calibrate
from hybrid10 import infer
from m100_three_joint import (
    BOUNDARIES,
    FEATURES,
    NODES,
    TelemetryEncoder,
    dump,
    encode,
    quantized,
    read,
    targets,
)
from predict_m100_three import Predictor
from run_selective_heating import tune as heating
from run_selective_heating import verify_fixed
from soft10 import select, soft_spec
from temporal_combined import balanced_table, predict
from temporal_joint_gain import KEYS
from temporal_joint_gain import tune as joint
from temporal_strong_gain import tune as strong
from tree10 import calibrate_node, margins, tune_paths


def inputs(data, out, part):
    enc = TelemetryEncoder.from_dict(json.loads((out / "encoder.json").read_text()))
    base = json.loads((out / "baselines.json").read_text())
    raw = read(data, part)
    return encode(raw, base, enc, ah.load_altai_spec(out / "memory.npz"))


def calibrate_readout(out, cal):
    x, y = cal["x"], cal["y"]
    # As in joint_gain, quantize all incoming weights before removing the hidden path.
    # Select thresholds on the actual 12-channel inference input.
    trials = []
    for epoch in range(1, 6):
        w = quantized(out / "global", epoch)[:12]
        t = calibrate(x, w, y, 10)
        v = votes(x, w, t)
        score = summary(v.argmax(1), y)["macro_f1"]
        print("Global", epoch, score, flush=True)
        trials.append((score, w, t, v))
    idx = int(np.argmax([r[0] for r in trials]))
    _, w, t, v = trials[idx]
    nodes = []
    for name, (keep, positive) in zip(NODES, targets(y)):
        weights = []
        for epoch in range(1, 6):
            b = quantized(out / name, epoch)[:12]
            score, u, cut = calibrate_node(x[keep], b, positive[keep])
            weights.append((score, b, u, cut, epoch))
        nodes.append(max(weights, key=lambda item: item[0]))
    b = np.column_stack([r[1] for r in nodes])
    u = np.concatenate([r[2] for r in nodes])
    diff = margins(x, b, u)
    cuts = tune_paths(diff, y, [r[3] for r in nodes])
    gains, _ = select(v, diff >= cuts, y)
    b[:, :20] = quantized(out / "balanced", nodes[0][4])[:12]
    original = w, t, b, u, cuts, np.array(gains)
    combined, heat = heating(x, y, original, make_table=balanced_table)
    verify_fixed(original, combined)
    parent, score_grid = strong(x, y, combined)
    params, choice, grid = joint(x, y, parent)
    w, t, b, u, cuts, gains = params
    graph = soft_spec(
        np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
    )
    audit = ah.audit_altai_network(graph)
    for k in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(k, None)
    if (
        not (audit["within_4_unique_weights"] and audit["within_8bit_weights"])
        or audit["bias_out_of_range_neurons"]
    ):
        raise ValueError("invalid export")
    ah.save_altai_spec(graph, out / "graph.npz")
    np.savez_compressed(out / "parameters.npz", **dict(zip(KEYS, params)))
    np.savez_compressed(out / "grid.npz", **grid)
    report = {
        "features": FEATURES,
        "delta_boundaries_C": BOUNDARIES,
        "seed": 0,
        "neurons": {"memory": 12, "head": 130, "gate": 4, "compare": 10, "winner": 5},
        "hidden_at_inference": False,
        "active_ticks": 10,
        "reset_ticks": 1,
        "global_epoch": idx + 1,
        "global_scores": [r[0] for r in trials],
        "specialist_epochs": {k: v[4] for k, v in zip(NODES, nodes)},
        "heating": heat,
        "strong": score_grid,
        "joint": choice,
        "thresholds_global": t[::10],
        "thresholds_specialists": u[::10],
        "gates": cuts,
        "gains": gains,
        "audit": audit,
        "cal": summary(predict(x, params), y),
    }
    dump(out / "model.json", report)
    print("frozen", report["cal"]["macro_f1"], gains, flush=True)


def validate(data, out):
    graph = ah.load_altai_spec(out / "graph.npz")
    with np.load(out / "parameters.npz") as z:
        params = tuple(z[k] for k in KEYS)
    # Exhaustive KNP comparison, including the input patterns absent from the sample.
    patterns = np.arange(4096)[:, None] >> np.arange(12) & 1
    lut = infer(graph, patterns.astype(np.uint8))
    np.testing.assert_array_equal(lut, predict(patterns, params))
    np.save(out / "winner.npy", lut.astype(np.uint8))
    print("KNP matches NumPy for all 4096 patterns", flush=True)
    validation = inputs(data, out, "val")
    x, y = validation["x"], validation["y"]
    indices = x @ (1 << np.arange(12))
    pred = lut[indices]
    np.testing.assert_array_equal(pred, predict(x, params))
    # Also replay the sequence with actual cross-window resets.
    sequence = infer(graph, x[:1024])
    np.testing.assert_array_equal(sequence, pred[: len(sequence)])
    # Independent streaming implementation only sees the three current readings.
    device, ts, raw, starts = read(data, "val")
    portable = np.empty(len(ts), int)
    for i, j in zip(starts, np.r_[starts[1:], len(ts)]):
        stream = Predictor(out, device[i])
        portable[i:j] = [stream.update(*r[:3]) for r in raw[i:j]]
    valid = np.flatnonzero(np.isfinite(raw[:, 0] + raw[:, 3]))
    order = valid[np.lexsort((device[valid], ts[valid]))]
    np.testing.assert_array_equal(ts[order], validation["ts"])
    np.testing.assert_array_equal(device[order], validation["device"])
    np.testing.assert_array_equal(portable[order], pred)
    global_pred = votes(x, *params[:2]).argmax(1)
    report = summary(pred, y)
    report.update(
        streaming_predictions_verified=len(pred),
        knp_patterns_verified=len(lut),
        sequence_verified=len(sequence),
        global_only=summary(global_pred, y),
        actual_counts=np.bincount(y, minlength=5),
        predicted_counts=np.bincount(pred, minlength=5),
        device_count=len(np.unique(validation["device"])),
    )
    np.savez_compressed(
        out / "val_predictions.npz",
        **validation,
        prediction=pred,
        global_only=global_pred,
    )
    dump(out / "val_metrics.json", report)
    print("val", report["macro_f1"], report["class_accuracy"], report["3"], report["4"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        cal = inputs(args.data, args.out, "cal")
        np.savez_compressed(args.out / "cal.npz", **cal)
        calibrate_readout(args.out, cal)
    validate(args.data, args.out)
