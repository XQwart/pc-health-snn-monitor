"""Additional candidates evaluated on train-only rolling splits."""

import json
import sys
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from encoder_skip import inputs
from evaluate_competitive256 import graph_spec, votes
from evaluate_hybrid10 import summary
from evaluate_multitick import calibrate
from forecast_data import load_split
from hybrid10 import TICKS, infer
from pair_mix import LEVELS, PAIRS, choose, combine, project
from run_soft_joint import quantized
from temporal_cv import FOLDS, MIX, OUT, SEEDS

EXTRA = (
    "soft_no_hidden",
    "low",
    "heating",
    "balanced",
    "dual",
    "dual_original",
    "pair",
)
DEST = Path("runs/temporal_cv13")
GRID = tuple(f"{fold}/seed{s}" for fold in FOLDS for s in SEEDS)


def save(r, name, ts, y, pred):
    if r in RUNS:
        folder, key = {
            "soft_no_hidden": ("selective_low_full/baseline", "pred"),
            "low": ("selective_low_full/selected", "pred"),
            "heating": ("selective_heating_full", "pred"),
            "balanced": ("balanced_heating_full", "pred"),
            "dual": ("dual_memory_full", "dual"),
            "dual_original": ("dual_memory_full", "original"),
            "pair": ("encoder_mix_pair", "scaled"),
        }[name]
        with np.load(Path("runs") / folder / r / "val_predictions.npz") as old:
            for k, v in (("timestamps", ts), ("y", y), (key, pred)):
                np.testing.assert_array_equal(old[k], v)
    with np.load(OUT / r / "val.npz") as old:
        np.testing.assert_array_equal(ts, old["ts"])
        np.testing.assert_array_equal(y, old["y"])
    np.savez_compressed(DEST / r / f"{name}.npz", ts=ts, y=y, pred=pred)
    print(r, name, "KNP OK", flush=True)


def pair(raw, r):
    lines = np.load(MIX / r / "lines.npy")
    x, y, _ = inputs(raw, r, "cal", lines)
    epoch = json.loads((OUT / r / "cal.json").read_text())["mix"]["epoch"]
    original = quantized(MIX / r / "global", epoch)
    projected = {a: project(original, a) for a in LEVELS}
    blocks = np.array_split(np.arange(len(y)), 3)
    scores = []
    trials = []
    for a, b in PAIRS:
        w = combine(projected[a], projected[b])
        t = calibrate(x, w, y, TICKS)
        pred = votes(x, w, t).argmax(1)
        scores.append([summary(pred[i], y[i])["macro_f1"] for i in blocks])
        trials.append((w, t))
    idx = choose(scores)
    w, t = trials[idx]
    (DEST / r / "pair.json").write_text(
        json.dumps(
            {"epoch": epoch, "pairs": PAIRS, "blocks": scores, "alpha": PAIRS[idx]},
            indent=2,
        )
    )
    x, y, ts = inputs(raw, r, "val", lines)
    pred = infer(graph_spec(w, t), x)
    np.testing.assert_array_equal(pred, votes(x, w, t).argmax(1))
    save(r, "pair", ts, y, pred)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for r in sys.argv[2:] or GRID:
        if r not in GRID:
            raise ValueError(r)
        (DEST / r).mkdir(parents=True, exist_ok=True)
        pair(raw, r)
