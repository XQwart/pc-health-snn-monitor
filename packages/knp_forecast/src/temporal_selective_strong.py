"""Select two thresholds and the Strong margin cut on calibration windows only."""

import json
import sys
from pathlib import Path

import numpy as np
from forecast_data import load_split
from hybrid10 import infer
from run_selective_heating import parameters, tune
from soft10 import soft_spec
from temporal_combined import balanced_table, predict
from temporal_soft import data
from temporal_strong import ALL, GRID, INDEX, OUTPUT, STRONG
from tree10 import margins

ROOT = Path("runs/temporal_cv16")
MODELS = ALL + ("selective_strong",)


def verify(original, selected):
    for i, (a, b) in enumerate(zip(original, selected, strict=True)):
        if i in (3, 4):
            allowed = STRONG if i == 3 else INDEX
            a, b = np.delete(a, allowed), np.delete(b, allowed)
        np.testing.assert_array_equal(a, b)


def evaluate(raw, r):
    if r not in GRID:
        raise ValueError(r)
    fold = r.split("/")[0]
    out = ROOT / r
    out.mkdir(parents=True, exist_ok=True)
    old = parameters(OUTPUT / r)
    x, _, y, _ = data(raw, fold, "cal")
    selected, info = tune(x, y, old, make_table=balanced_table, node=INDEX)
    verify(old, selected)
    w, t, b, u, cuts, gains = selected
    graph = soft_spec(
        np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
    )
    info.update(
        input_lines=graph.n_inputs,
        max_fanin=int(np.bincount(graph.projections[0].post).max()),
    )
    (out / "cal.json").write_text(json.dumps(info, indent=2, default=int))
    np.savez_compressed(
        out / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts, gains=gains
    )
    x, _, y, ts = data(raw, fold, "val")
    with np.load(OUTPUT / r / "val.npz") as z:
        np.testing.assert_array_equal(ts, z["ts"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(predict(x, old), z["strong"])
        archive = {k: z[k] for k in ALL}
        old_bit = z["new_bit"]
    new_bit = margins(x, b, u)[:, INDEX] >= cuts[INDEX]
    pred = infer(graph, x)
    np.testing.assert_array_equal(pred, predict(x, selected))
    np.testing.assert_array_equal(
        pred[old_bit == new_bit], archive["strong"][old_bit == new_bit]
    )
    np.savez_compressed(
        out / "val.npz",
        ts=ts,
        y=y,
        selective_strong=pred,
        **archive,
        old_bit=old_bit,
        new_bit=new_bit,
    )
    print(r, "KNP OK", info["before"], info["after"], flush=True)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:] or GRID:
        evaluate(raw, run)
