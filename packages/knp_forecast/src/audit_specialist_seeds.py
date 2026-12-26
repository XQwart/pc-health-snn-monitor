"""Recompute the original and new Macro-F1 values directly from temperature labels."""

import argparse
from pathlib import Path

import numpy as np
from audit_homeostatic import metrics, split_check
from audit_homeostatic_inputs import bounds, raw_splits, targets
from compare_dual_memory import read
from compare_specialist_seeds import NEW, POOLED, PREVIOUS, SMALL, TEST, VAL
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump
from run_specialist_seeds import SEEDS, WIDTHS, location
from run_specialist_wta import BASE, features


def check(root, raw):
    train, test = raw_splits(raw)
    previous = read(PREVIOUS)
    result = read(root / "comparison.json")
    totals = {}
    labels = {}
    for r in RUNS:
        fold = r.split("/")[0]
        for s, (i, j) in bounds(fold, train.rows, test.rows).items():
            data = test if s == "test" else train
            y = targets(data.values[i:j], data.metrics)
            if s in ("fit", "cal"):
                np.testing.assert_array_equal(y, features(BASE / r, s)[1])
                continue
            _, p, _ = split_check(BASE / r, s, data.timestamps[i : j - 1], y)
            labels[r, s] = (y, p)
            totals[r + " " + s] = len(y)

    def score(width, seed=None):
        rows = {}
        pooled = []
        for (r, s), (y, base) in labels.items():
            idx = np.flatnonzero(np.isin(base, [2, 3]))
            pred = base.copy()
            if seed is None:
                source = PREVIOUS.parent / r
                if width == 20:
                    with np.load(source / "control20" / f"{s}.npz") as z:
                        np.testing.assert_array_equal(idx, z["indices"])
                        pred[idx] = z["pred"]
                else:
                    with np.load(source / f"{s}_predictions.npz") as z:
                        pred = z["pred"]
            else:
                with np.load(location(root, seed, r, width) / "decisions.npz") as z:
                    np.testing.assert_array_equal(idx, z[s + "_indices"])
                    pred[idx] = z[s + "_pred"]
            rows[r + " " + s] = metrics(y, pred)["macro_f1"]
            if s == "val" and r in RUNS[:3]:
                pooled.append(np.column_stack([y, pred]))
        rows[POOLED] = metrics(*np.vstack(pooled).T)["macro_f1"]
        for split, name in [("val", VAL), ("test", TEST)]:
            rows[name] = float(np.mean([rows[r + " " + split] for r in RUNS[2:]]))
        return rows

    differences = []
    for width, key in zip(WIDTHS, [SMALL, NEW]):
        for name, value in score(width).items():
            differences.append(abs(value - previous["scores"][name][key]))
        for seed in SEEDS:
            expected = result["runs"][str(seed)][f"A{width}"]["scores"]
            for name, value in score(width, seed).items():
                differences.append(abs(value - expected[name]))
    if max(differences) > 1e-12:
        raise ValueError("Macro-F1 mismatch against raw temperature labels")
    audit = {
        "windows": totals,
        "scores_checked": len(differences),
        "max_abs_difference": max(differences),
    }
    dump(root / "raw_check.json", audit)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    check(args.output, args.raw)
