"""Recalibrate on cal, freeze all decisions, then verify held-out KNP forecasts."""

import json
import sys
from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds, rebuild_encoder
from encoder_skip import BASE, encoder, inputs
from evaluate_competitive256 import graph_spec, votes
from evaluate_hybrid10 import summary
from evaluate_multitick import calibrate
from fixed_mix import DIRECT, project
from forecast_data import load_split
from hybrid10 import TICKS, infer
from mix_encoder_skip import select
from run_soft_joint import quantized
from scale_mix import ALPHAS, FINE, MIX, pick, stable_pick
from temporal_fit import GAIN

OUT = Path("runs/temporal_cv")
FOLDS = ("f40", "f50", "f60")
SEEDS = range(3)
MODELS = ("base", "mix", "fixed", "coarse", "stable", "gain")


def verify_fit(raw, r):
    fold, name = r.split("/")
    seed = int(name[4:])
    stop = bounds(fold, raw.rows, 0)["cal"][1]
    if rebuild_encoder(raw, stop).to_dict() != encoder(fold).to_dict():
        raise ValueError("encoder fitted outside protocol")
    x, y, _ = inputs(raw, r, "fit", slice(None))
    lines, (weights, mask), _, _ = select(
        x[:, DIRECT:], y, encoder(fold).labels(), seed
    )
    for root in (BASE, MIX, GAIN):
        if root != BASE:
            np.testing.assert_array_equal(lines, np.load(root / r / "lines.npy"))
        if root == GAIN:
            weights[DIRECT:] *= 0.75
        with np.load(root / r / "global/initial.npz") as z:
            stop = DIRECT if root == BASE else len(weights)
            np.testing.assert_array_equal(weights[:stop], z["weights"])
            np.testing.assert_array_equal(mask[:stop], z["head_mask"])
    return lines


def tune(r, x, y):
    selected = {}
    info = {}
    blocks = np.array_split(np.arange(len(y)), 3)

    def evaluate(w):
        t = calibrate(x[:, : len(w)], w, y, TICKS)
        pred = votes(x[:, : len(w)], w, t).argmax(1)
        return (
            (w, t),
            summary(pred, y)["macro_f1"],
            [summary(pred[b], y[b])["macro_f1"] for b in blocks],
        )

    for name, root in (("base", BASE), ("mix", MIX), ("gain", GAIN)):
        trials = [evaluate(quantized(root / r / "global", i)) for i in range(1, 6)]
        scores = [v[1] for v in trials]
        i = int(np.argmax(scores))
        selected[name] = trials[i][0]
        info[name] = {"epoch": i + 1, "scores": scores}
        print(r, name, i + 1, flush=True)
    grid = {
        a: evaluate(project(selected["mix"][0], a)) for a in sorted(set(ALPHAS + FINE))
    }
    chosen = {
        "fixed": 0.75,
        "coarse": ALPHAS[pick([grid[a][1] for a in ALPHAS])],
        "stable": FINE[stable_pick([grid[a][2] for a in FINE])],
    }
    for name, a in chosen.items():
        selected[name] = grid[a][0]
    info.update(
        alpha=chosen, grid={a: {"score": v[1], "blocks": v[2]} for a, v in grid.items()}
    )
    return selected, info


def evaluate_run(raw, r):
    lines = verify_fit(raw, r)
    x, y, _ = inputs(raw, r, "cal", lines)
    selected, info = tune(r, x, y)
    folder = OUT / r
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cal.json").write_text(json.dumps(info, indent=2))
    x, y, ts = inputs(raw, r, "val", lines)
    results = {}
    cached = {}
    for name in MODELS:
        w, t = selected[name]
        data = x[:, : len(w)]
        key = (w.shape, w.tobytes(), t.tobytes())
        if key not in cached:
            pred = infer(graph_spec(w, t), data)
            np.testing.assert_array_equal(pred, votes(data, w, t).argmax(1))
            cached[key] = pred
        results[name] = cached[key]
        print(r, name, "KNP OK", flush=True)
    np.savez_compressed(folder / "val.npz", ts=ts, y=y, **results)


if __name__ == "__main__":
    raw = load_split(Path(sys.argv[1]), "train")
    for run in sys.argv[2:]:
        evaluate_run(raw, run)
