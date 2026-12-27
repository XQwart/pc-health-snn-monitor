"""Recalibrate the Soft families on cal and replay validation in KNP CPU."""

import json
import sys
from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds
from audit_homeostatic_inputs import targets as raw_targets
from balanced_heating import ARCHIVE, MEM, schedule
from dual_memory import SLOW
from encoder_skip import BASE
from evaluate_competitive256 import votes
from evaluate_expansion256 import hidden
from evaluate_hybrid10 import summary
from evaluate_multitick import calibrate
from evaluate_tree10 import select_node
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from run_selective_heating import tune as heating
from run_selective_low import tune as low
from run_soft_joint import quantized
from soft10 import scores, select, soft_spec
from temporal_cv import OUT
from temporal_extra import DEST, GRID, save
from temporal_extra_fit import BALANCED, DUAL
from train_tree10 import NODES, targets
from tree10 import margins, tune_paths


def data(raw, fold, split):
    a, b = bounds(fold, raw.rows, 0)[split]
    y = raw_targets(raw.values[a:b], raw.metrics)
    x, labels = load_data(MEM / fold / "ordinal", split)
    d, other = load_data(DUAL / fold / "ordinal", split)
    np.testing.assert_array_equal(y, labels[: len(y)])
    np.testing.assert_array_equal(y, other)
    np.testing.assert_array_equal(x[: len(y), ~SLOW], d[:, ~SLOW])
    return x[: len(y)], d, y, raw.timestamps[a : b - 1]


def specialists(folder, x, y):
    nodes = [
        select_node(folder / name, x[keep], positive[keep])
        for name, (keep, positive) in zip(NODES, targets(y))
    ]
    b = np.column_stack([n[0] for n in nodes])
    u = np.concatenate([n[1] for n in nodes])
    cuts = tune_paths(margins(x, b, u), y, [n[2] for n in nodes])
    return b, u, cuts, {k: n[3]["epoch"] for k, n in zip(NODES, nodes)}


def tune_soft(r, x, y):
    epoch = json.loads((OUT / r / "cal.json").read_text())["base"]["epoch"]
    w = quantized(BASE / r / "global", epoch)[:336]
    t = calibrate(x, w, y, TICKS)
    h = hidden(ARCHIVE / r, "cal")
    np.testing.assert_array_equal(h, hidden(BASE / r, "cal"))
    b, u, cuts, epochs = specialists(ARCHIVE / r, np.column_stack([x, h]), y)
    b = b[:336]
    diff = margins(x, b, u)
    cuts = tune_paths(diff, y, cuts)
    gains, _ = select(votes(x, w, t), diff >= cuts, y)
    base = w, t, b, u, cuts, gains
    lo, lo_info = low(x, y, base)
    heat, heat_info = heating(x, y, base)
    balanced = b.copy()
    balanced[:, :20] = quantized(BALANCED / r / "heating", epochs["heating"])[:336]
    params = {
        "soft_no_hidden": base,
        "low": lo,
        "heating": heat,
        "balanced": (w, t, balanced, u, cuts, gains),
    }
    return params, {
        "epoch": epoch,
        "nodes": epochs,
        "gains": gains,
        "cuts": cuts.tolist(),
        "low": lo_info["after"],
        "heating": heat_info["after"],
    }


def tune_dual(r, d, y):
    trials = []
    values = []
    for epoch in range(1, 6):
        w = quantized(DUAL / r / "global", epoch)
        t = calibrate(d, w, y, TICKS)
        trials.append((w, t))
        values.append(summary(votes(d, w, t).argmax(1), y)["macro_f1"])
    i = int(np.argmax(values))
    w, t = trials[i]
    b, u, cuts, epochs = specialists(DUAL / r, d, y)
    gains, _ = select(votes(d, w, t), margins(d, b, u) >= cuts, y)
    return (w, t, b, u, cuts, gains), {
        "epoch": i + 1,
        "nodes": epochs,
        "gains": gains,
        "cuts": cuts.tolist(),
        "scores": values,
    }


def evaluate(raw, r):
    folder = DEST / r
    folder.mkdir(parents=True, exist_ok=True)
    fold = r.split("/")[0]
    _, _, fit_y, _ = data(raw, fold, "fit")
    with np.load(BALANCED / r / "sampling.npz") as z:
        np.testing.assert_array_equal(z["indices"], schedule(fit_y))
    x, d, y, _ = data(raw, fold, "cal")
    variants, info = tune_soft(r, x, y)
    dual, info["dual"] = tune_dual(r, d, y)
    variants.update(dual=dual, dual_original=dual)
    (folder / "soft.json").write_text(json.dumps(info, indent=2, default=int))
    x, d, y, ts = data(raw, fold, "val")
    for name, (w, t, b, u, cuts, gains) in variants.items():
        features = d if name == "dual" else x
        ref = scores(
            votes(features, w, t), margins(features, b, u) >= cuts, gains
        ).argmax(1)
        graph = soft_spec(
            np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
        )
        print(
            r,
            name,
            "input lines",
            graph.n_inputs,
            "max fan-in",
            np.bincount(graph.projections[0].post).max(),
            flush=True,
        )
        pred = infer(graph, features)
        np.testing.assert_array_equal(pred, ref)
        save(r, name, ts, y, pred)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for r in sys.argv[2:] or GRID:
        if r not in GRID:
            raise ValueError(r)
        evaluate(raw, r)
