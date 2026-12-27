"""Calibrate separate frozen-center scales for classes 0–2 and 3–4."""

import argparse
import json
from itertools import product
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from encoder_skip import inputs
from evaluate_competitive256 import graph_spec, votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import calibrate
from fixed_mix import DIRECT, project
from forecast_data import load_split
from hybrid10 import TICKS
from scale_mix import FINE, MIX, evaluate

STABLE = Path("runs/encoder_mix_stable")
LEVELS = (0.70, 0.75, 0.80, 0.85, 1.0)
PAIRS = tuple(product(LEVELS, repeat=2))


def choose(scores, diagonal=False):
    if np.shape(scores) != (len(PAIRS), 3) or not np.isfinite(scores).all():
        raise ValueError("expected three scores per scale pair")

    def rank(i):
        a, b = PAIRS[i]
        return min(scores[i]), float(np.mean(scores[i])), round(3 * a + 2 * b, 2), b

    return max(
        (i for i, (a, b) in enumerate(PAIRS) if not diagonal or a == b), key=rank
    )


def combine(low, high):
    if (
        low.shape != high.shape
        or low.shape[1] != 50
        or not np.array_equal(low[:DIRECT], high[:DIRECT])
    ):
        raise ValueError("incompatible projections")
    return np.column_stack([low[:, :30], high[:, 30:]])


def fit(train, root, r):
    src = MIX / r
    out = root / r
    out.mkdir(parents=True)
    lines = np.load(src / "lines.npy")
    np.save(out / "lines.npy", lines)
    x, y, _ = inputs(train, r, "cal", lines)
    blocks = np.array_split(np.arange(len(y)), 3)
    with np.load(src / "parameters.npz") as old:
        original = old["weights"]
    projected = {a: project(original, a) for a in LEVELS}
    prev = json.loads((STABLE / r / "model.json").read_text())
    with np.load(STABLE / r / "grid.npz") as z:
        old_w, old_t = z["weights"], z["thresholds"]
    scores = []
    pooled = []
    weights = []
    thresholds = []
    audits = []
    for a, b in PAIRS:
        w = combine(projected[a], projected[b])
        if w[:DIRECT].tobytes() != original[:DIRECT].tobytes():
            raise ValueError("memory or Hidden weights changed")
        t = calibrate(x, w, y, TICKS)
        graph = graph_spec(w, t)
        audit = ah.audit_altai_network(graph)
        if (
            not audit["within_4_unique_weights"]
            or not audit["within_8bit_weights"]
            or audit["bias_out_of_range_neurons"]
            or any(
                p["max_fanin_per_neuron"] > 512 for p in audit["populations"].values()
            )
        ):
            raise ValueError("invalid graph")
        for key in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
            audit.pop(key, None)
        audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
        pred = votes(x, w, t).argmax(1)
        scores.append([summary(pred[i], y[i])["macro_f1"] for i in blocks])
        pooled.append(summary(pred, y)["macro_f1"])
        if a == b:
            i = FINE.index(a)
            np.testing.assert_array_equal(w, old_w[i])
            np.testing.assert_array_equal(t, old_t[i])
            np.testing.assert_array_equal(scores[-1], prev["blocks"][i])
        weights.append(w)
        thresholds.append(t)
        audits.append(audit)
    idx = choose(scores)
    diag = choose(scores, True)
    if PAIRS[diag][0] != prev["selected_alpha"]:
        raise ValueError("diagonal does not reproduce previous selection")
    ah.save_altai_spec(graph_spec(weights[idx], thresholds[idx]), out / "global.npz")
    np.savez_compressed(
        out / "grid.npz", weights=weights, thresholds=thresholds, alphas=PAIRS
    )
    dump(
        out / "model.json",
        {
            "epoch": prev["epoch"],
            "fixed_centers": True,
            "alphas": PAIRS,
            "blocks": scores,
            "cal_macro": pooled,
            "support": [np.bincount(y[i], minlength=5).tolist() for i in blocks],
            "selected_alpha": PAIRS[idx],
            "diagonal": PAIRS[diag][0],
            "audit": audits[idx],
            "physical_altai_checked": False,
        },
    )
    print(r, PAIRS[idx], scores[idx], PAIRS[diag], scores[diag], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["all", "fit", "evaluate"], default="all")
    args = p.parse_args()
    if args.stage != "evaluate":
        train = load_split(args.raw, "train")
        for run in RUNS:
            fit(train, args.output, run)
    if args.stage != "fit":
        for run in RUNS:
            evaluate(args.raw, args.output, run)
