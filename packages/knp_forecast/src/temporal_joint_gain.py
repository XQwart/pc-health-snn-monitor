"""Joint calibration of Heating and Strong gains against original_gain."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from altai_hardware import audit_altai_network
from evaluate_competitive256 import votes
from forecast_data import load_split
from hybrid10 import infer
from run_selective_heating import alarms, block_ids, eligible, macro
from soft10 import scores, soft_spec
from temporal_combined import predict
from temporal_soft import data
from temporal_strong_gain import ALL, GRID, LEVELS
from temporal_strong_gain import ROOT as PREVIOUS
from tree10 import margins

ROOT = Path("runs/temporal_cv19")
MODELS = ALL + ("joint_gain",)
PAIRS = tuple(product(LEVELS, repeat=2))
KEYS = ("w", "t", "b", "u", "cuts", "gains")


def choose(cm, initial):
    valid = eligible(cm, cm[initial])
    blocks = macro(cm)
    pooled = macro(cm.sum(1))
    h, s = PAIRS[initial]

    def rank(i):
        a, b = PAIRS[i]
        return (
            blocks[i].min(),
            blocks[i].mean(),
            pooled[i],
            -abs(a - h) - abs(b - s),
            -a,
            -b,
        )

    return max(np.flatnonzero(valid), key=rank, default=initial), valid


def tune(x, y, params):
    w, t, b, u, cuts, gains = params
    v = votes(x, w, t)
    bits = margins(x, b, u) >= cuts
    initial = PAIRS.index(tuple(gains[1:3]))
    offsets = 25 * block_ids(len(y)) + 5 * y.astype(int)
    trial = gains.copy()
    cm = np.empty((len(PAIRS), 4, 5, 5), dtype=np.int64)
    for i, pair in enumerate(PAIRS):
        trial[1:3] = pair
        pred = scores(v, bits, trial).argmax(1)
        cm[i] = np.bincount(offsets + pred, minlength=100).reshape(4, 5, 5)
    best, valid = choose(cm, initial)
    trial[1:3] = PAIRS[best]
    blocks = macro(cm)
    pooled = macro(cm.sum(1))
    fp = alarms(cm.sum(1))

    def metrics(i):
        return {
            "pair": PAIRS[i],
            "blocks": blocks[i].tolist(),
            "macro": float(pooled[i]),
            "fp": fp[i].tolist(),
        }

    return (
        (w, t, b, u, cuts, trial),
        {
            "before": metrics(initial),
            "after": metrics(best),
            "eligible": int(valid.sum()),
        },
        {"pairs": PAIRS, "confusion": cm, "eligible": valid},
    )


def evaluate(raw, r):
    if r not in GRID:
        raise ValueError(r)
    fold = r.split("/")[0]
    out = ROOT / r
    out.mkdir(parents=True, exist_ok=True)
    with np.load(PREVIOUS / r / "original_gain.npz") as z:
        old = tuple(z[k] for k in KEYS)
    x, _, y, _ = data(raw, fold, "cal")
    selected, info, grid = tune(x, y, old)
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
    info.update(
        input_lines=graph.n_inputs,
        max_fanin=int(
            max(p["max_fanin_per_neuron"] for p in audit["populations"].values())
        ),
    )
    (out / "cal.json").write_text(json.dumps(info, indent=2))
    np.savez_compressed(out / "grid.npz", **grid)
    np.savez_compressed(
        out / "parameters.npz", **dict(zip(KEYS, selected, strict=True))
    )
    x, _, y, ts = data(raw, fold, "val")
    with np.load(PREVIOUS / r / "val.npz") as z:
        np.testing.assert_array_equal(ts, z["ts"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(predict(x, old), z["original_gain"])
        predictions = {k: z[k] for k in ALL}
    pred = infer(graph, x)
    np.testing.assert_array_equal(pred, predict(x, selected))
    np.savez_compressed(out / "val.npz", ts=ts, y=y, joint_gain=pred, **predictions)
    print(r, "KNP OK", info["before"]["pair"], info["after"]["pair"], flush=True)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:] or GRID:
        evaluate(raw, run)
