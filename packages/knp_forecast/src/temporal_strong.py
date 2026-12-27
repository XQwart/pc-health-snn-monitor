"""Balanced Resource STDP for Strong, keeping all other combined parameters."""

import json
import sys
from pathlib import Path

import numpy as np
from balanced_heating import ARCHIVE, EPOCHS, MEM, schedule
from evaluate_expansion256 import hidden
from expansion256 import initialize_head
from forecast_data import load_split
from hybrid10 import infer
from run_soft_joint import quantized
from soft10 import soft_spec
from temporal_combined import DEST, GRID, MODELS, ROOT, predict
from temporal_soft import data
from train_hybrid10 import train_teacher
from train_tree10 import NODES, targets
from tree10 import margins

OUTPUT = Path("runs/temporal_cv15")
ALL = MODELS + ("strong",)
INDEX = NODES.index("strong")
STRONG = slice(20 * INDEX, 20 * (INDEX + 1))


def sampling(y):
    keep, positive = targets(y)[INDEX]
    binary = positive[keep].astype(int)
    return keep, binary, schedule(binary)


def fit(raw, r, out):
    fold, name = r.split("/")
    x, _, y, _ = data(raw, fold, "fit")
    keep, binary, plan = sampling(y)
    old = ARCHIVE / r
    seed = int(name[4:]) + 1000 * INDEX
    init = initialize_head(seed)
    with np.load(old / "strong/initial.npz") as z:
        np.testing.assert_array_equal(init[0], z["weights"])
        np.testing.assert_array_equal(init[1], z["head_mask"])
    original = json.loads((old / "strong/training.json").read_text())
    if (
        original["fit_windows"] != len(binary)
        or len(original["epochs"]) != EPOCHS
        or original["seed"] != seed
    ):
        raise ValueError("unmatched training budget")
    np.savez_compressed(out / "sampling.npz", fit_indices=np.flatnonzero(keep)[plan])
    train_teacher(
        MEM / fold / "ordinal",
        out / "strong",
        seed,
        EPOCHS,
        np.column_stack([x, hidden(old, "fit")])[keep],
        binary[:, None] == (np.arange(20) >= 10),
        init=init,
        epoch_indices=plan,
    )
    return np.bincount(binary).tolist()


def replace_strong(original, weights):
    w, t, b, u, cuts, gains = original
    new = b.copy()
    new[:, STRONG] = weights
    return w, t, new, u, cuts, gains


def evaluate(raw, r):
    if r not in GRID:
        raise ValueError(r)
    out = OUTPUT / r
    out.mkdir(parents=True, exist_ok=True)
    counts = fit(raw, r, out)
    epoch = json.loads((DEST / r / "soft.json").read_text())["nodes"]["strong"]
    with np.load(ROOT / r / "parameters.npz") as z:
        old = tuple(z[k] for k in ("w", "t", "b", "u", "cuts", "gains"))
    np.testing.assert_array_equal(
        quantized(ARCHIVE / r / "strong", epoch)[:336], old[2][:, STRONG]
    )
    params = replace_strong(old, quantized(out / "strong", epoch)[:336])
    w, t, b, u, cuts, gains = params
    graph = soft_spec(
        np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
    )
    meta = {
        "epoch": epoch,
        "fit_counts": counts,
        "changed_weights": int((b != old[2]).sum()),
        "input_lines": graph.n_inputs,
        "max_fanin": int(np.bincount(graph.projections[0].post).max()),
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        out / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts, gains=gains
    )
    x, _, y, ts = data(raw, r.split("/")[0], "val")
    with np.load(ROOT / r / "val.npz") as z:
        np.testing.assert_array_equal(ts, z["ts"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(predict(x, old), z["combined"])
        archive = {k: z[k] for k in MODELS}
    pred = infer(graph, x)
    np.testing.assert_array_equal(pred, predict(x, params))

    def decision(weights):
        return margins(x, weights, u)[:, INDEX] >= cuts[INDEX]

    np.savez_compressed(
        out / "val.npz",
        ts=ts,
        y=y,
        strong=pred,
        **archive,
        old_bit=decision(old[2]),
        new_bit=decision(b),
    )
    print(r, "KNP OK", meta, flush=True)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:] or GRID:
        evaluate(raw, run)
