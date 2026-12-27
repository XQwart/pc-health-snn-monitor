"""Recalibrate only Heating on the balanced weights, then replay in KNP CPU."""

import json
import sys
from pathlib import Path

import numpy as np
from balanced_heating import schedule
from evaluate_competitive256 import votes
from evaluate_multitick import spike_counts
from forecast_data import load_split
from hybrid10 import TICKS, infer
from run_selective_heating import tune, verify_fixed
from run_selective_low import threshold_table
from soft10 import scores, soft_spec
from temporal_compare13 import ALL, DEST, GRID
from temporal_soft import BALANCED, data, tune_soft
from tree10 import margins

ROOT = Path("runs/temporal_cv14")
MODELS = ALL + ("combined",)


def balanced_table(currents, weights, initial):
    """Keep the original threshold on partitioned heads, cap only the search grid."""
    cap = 176 * int(np.abs(weights).max(0).min())
    if initial <= cap:
        return threshold_table(currents, weights, initial)
    if cap <= 0:
        raise ValueError("empty Heating input")
    # The standard grid starts at 1. Its sampled maximum may be below cap.
    table = threshold_table(currents, weights, 1)
    original = spike_counts(currents, initial, TICKS).sum(1)
    return [(initial, original), *reversed(table)]


def predict(x, params):
    w, t, b, u, cuts, gains = params
    return scores(votes(x, w, t), margins(x, b, u) >= cuts, gains).argmax(1)


def evaluate(raw, r):
    if r not in GRID:
        raise ValueError(r)
    fold = r.split("/")[0]
    folder = ROOT / r
    folder.mkdir(parents=True, exist_ok=True)
    _, _, fit_y, _ = data(raw, fold, "fit")
    with np.load(BALANCED / r / "sampling.npz") as z:
        np.testing.assert_array_equal(z["indices"], schedule(fit_y))
    x, _, y, _ = data(raw, fold, "cal")
    variants, info = tune_soft(r, x, y)
    old = json.loads((DEST / r / "soft.json").read_text())
    for k, v in info.items():
        np.testing.assert_array_equal(v, old[k])
    original = variants["balanced"]
    selected, details = tune(x, y, original, make_table=balanced_table)
    verify_fixed(original, selected)
    w, t, b, u, cuts, gains = selected
    graph = soft_spec(
        np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
    )
    details.update(
        epoch=info["nodes"]["heating"],
        input_lines=graph.n_inputs,
        max_fanin=int(np.bincount(graph.projections[0].post).max()),
    )
    (folder / "cal.json").write_text(json.dumps(details, indent=2, default=int))
    np.savez_compressed(
        folder / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts, gains=gains
    )
    x, _, y, ts = data(raw, fold, "val")
    with np.load(DEST / r / "val.npz") as z:
        np.testing.assert_array_equal(ts, z["ts"])
        np.testing.assert_array_equal(y, z["y"])
        for k, params in variants.items():
            np.testing.assert_array_equal(predict(x, params), z[k])
        archived = {k: z[k] for k in ALL}
    pred = infer(graph, x)
    np.testing.assert_array_equal(pred, predict(x, selected))
    np.savez_compressed(folder / "val.npz", ts=ts, y=y, combined=pred, **archived)
    print(r, "KNP OK", details["before"], details["after"], flush=True)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:] or GRID:
        evaluate(raw, run)
