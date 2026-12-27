"""One-dimensional gain selection on cal for two frozen Strong variants."""

import json
import sys
from pathlib import Path

import numpy as np
from altai_hardware import audit_altai_network
from evaluate_competitive256 import votes
from evaluate_hybrid10 import summary
from forecast_data import load_split
from hybrid10 import infer
from run_selective_heating import parameters
from soft10 import scores, soft_spec
from temporal_combined import ROOT as COMBINED
from temporal_combined import predict
from temporal_selective_strong import GRID, MODELS
from temporal_selective_strong import ROOT as PREVIOUS
from temporal_soft import data
from temporal_strong import INDEX
from temporal_strong import OUTPUT as BALANCED
from tree10 import margins

ROOT = Path("runs/temporal_cv18")
SOURCES = {
    "original_gain": ("combined", COMBINED),
    "balanced_gain": ("strong", BALANCED),
}
ALL = MODELS + tuple(SOURCES)
GAIN = INDEX + 1
LEVELS = tuple(range(17))


def pick(values, initial):
    if (
        initial not in LEVELS
        or len(values) != len(LEVELS)
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid calibration grid")
    return max(LEVELS, key=lambda g: (values[g], -abs(g - initial), -g))


def tune(x, y, params):
    w, t, b, u, cuts, gains = params
    v = votes(x, w, t)
    bits = margins(x, b, u) >= cuts
    initial = int(gains[GAIN])
    grid = []
    trial = gains.copy()
    for level in LEVELS:
        trial[GAIN] = level
        pred = scores(v, bits, trial).argmax(1)
        grid.append(summary(pred, y)["macro_f1"])
    best = pick(grid, initial)
    trial[GAIN] = best
    return (w, t, b, u, cuts, trial), {
        "before": initial,
        "after": best,
        "levels": LEVELS,
        "macro_f1": grid,
    }


def evaluate(raw, r):
    if r not in GRID:
        raise ValueError(r)
    fold = r.split("/")[0]
    out = ROOT / r
    out.mkdir(parents=True, exist_ok=True)
    x, _, y, _ = data(raw, fold, "cal")
    choices = {}
    info = {}
    for name, (parent, source) in SOURCES.items():
        old = parameters(source / r)
        selected, meta = tune(x, y, old)
        w, t, b, u, cuts, gains = selected
        graph = soft_spec(
            np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
        )
        audit = audit_altai_network(graph)
        if (
            not audit["within_4_unique_weights"]
            or not audit["within_8bit_weights"]
            or audit["bias_out_of_range_neurons"]
        ):
            raise ValueError("invalid graph")
        meta.update(
            input_lines=graph.n_inputs,
            max_fanin=int(
                max(p["max_fanin_per_neuron"] for p in audit["populations"].values())
            ),
        )
        info[name] = meta
        choices[name] = (parent, old, selected, graph)
        np.savez_compressed(
            out / (name + ".npz"), w=w, t=t, b=b, u=u, cuts=cuts, gains=gains
        )
    (out / "cal.json").write_text(json.dumps(info, indent=2))
    x, _, y, ts = data(raw, fold, "val")
    with np.load(PREVIOUS / r / "val.npz") as z:
        np.testing.assert_array_equal(ts, z["ts"])
        np.testing.assert_array_equal(y, z["y"])
        predictions = {k: z[k] for k in MODELS}
    for name, (parent, old, selected, graph) in choices.items():
        np.testing.assert_array_equal(predict(x, old), predictions[parent])
        pred = infer(graph, x)
        np.testing.assert_array_equal(pred, predict(x, selected))
        predictions[name] = pred
        print(r, name, "KNP OK", info[name]["before"], info[name]["after"], flush=True)
    np.savez_compressed(out / "val.npz", ts=ts, y=y, **predictions)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:] or GRID:
        evaluate(raw, run)
