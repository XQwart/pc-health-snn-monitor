"""Blockwise calibration of Heating on the exported no-Hidden leader."""

import argparse
from pathlib import Path

import numpy as np
from compare_dual_memory import read
from compare_tree10 import RUNS
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from multitick_head import load_data
from run_selective_low import MEM, evaluate, export, setup, threshold_table
from soft10 import scores
from tree10 import margins

BASE = Path("runs/selective_low_full/baseline")
CUTS = np.arange(-100, 102)
BLOCKS = 4
EPS = 1e-12


def parameters(out):
    with np.load(out / "parameters.npz") as z:
        return tuple(z[k] for k in ("w", "t", "b", "u", "cuts", "gains"))


def block_ids(n):
    return np.repeat(
        np.arange(BLOCKS), [len(a) for a in np.array_split(np.arange(n), BLOCKS)]
    )


def confusion_grid(y, blocks, off, on, diff):
    """For cut c the switch is off on margins < c and on otherwise."""
    ids = (blocks * 5 + y.astype(int)) * 5

    def histogram(pred):
        code = (diff + 100) * BLOCKS * 25 + ids + pred
        return np.bincount(code, minlength=201 * BLOCKS * 25).reshape(201, BLOCKS, 5, 5)

    positive = histogram(on)
    delta = histogram(off) - positive
    prefix = np.zeros((len(CUTS), BLOCKS, 5, 5), dtype=np.int64)
    np.cumsum(delta, axis=0, out=prefix[1:])
    return prefix + positive.sum(0)


def macro(cm):
    return (
        2 * np.diagonal(cm, axis1=-2, axis2=-1) / np.maximum(1, cm.sum(-1) + cm.sum(-2))
    ).mean(-1)


def alarms(cm):
    return np.stack([cm[..., :k, k:].sum((-2, -1)) for k in (3, 4)], axis=-1)


def eligible(cm, baseline):
    per_block = macro(cm)
    pooled = cm.sum(1)
    old = macro(baseline)
    total = baseline.sum(0)
    return (
        (per_block.mean(1) > old.mean() + EPS)
        & ((per_block >= old - EPS).sum(1) >= 3)
        & (macro(pooled) > macro(total) + EPS)
        & np.all(alarms(pooled) <= alarms(total), axis=1)
    )


def tune(x, y, params, *, make_table=threshold_table, node=0):
    """Tune one binary specialist while scoring the complete Soft output."""
    if not 0 <= node < 4:
        raise ValueError("invalid specialist")
    start = node * 20
    group = slice(start, start + 20)
    w, t, b, u, cuts, gains = params
    before = [int(u[start]), int(u[start + 10]), int(cuts[node])]
    np.testing.assert_array_equal(u[group], np.repeat(before[:2], 10))
    v = votes(x, w, t)
    diff = margins(x, b, u)
    bits = diff >= cuts
    base = scores(v, bits, gains).argmax(1)
    bits[:, node] = False
    off = scores(v, bits, gains).argmax(1)
    bits[:, node] = True
    on = scores(v, bits, gains).argmax(1)
    blocks = block_ids(len(y))
    old = np.bincount(
        25 * blocks + 5 * y.astype(int) + base, minlength=25 * BLOCKS
    ).reshape(BLOCKS, 5, 5)
    tables = []
    for side, j in enumerate((start, start + 10)):
        weights = b[:, j : j + 10]
        tables.append(make_table(x.astype(np.int32) @ weights, weights, before[side]))
    # Prefer the nearest cut in a plateau. Original thresholds come first.
    order = np.argsort(np.abs(CUTS - before[2]), kind="stable")
    best = macro(old).mean()
    chosen = before
    best_cm = old
    allowed = 0
    for left, a in tables[0]:
        for right, c in tables[1]:
            cm = confusion_grid(y, blocks, off, on, c - a)
            valid = eligible(cm, old)
            allowed += int(valid.sum())
            if not valid.any():
                continue
            values = np.where(valid, macro(cm).mean(1), -1)
            idx = order[np.argmax(values[order])]
            if values[idx] > best + EPS:
                best = values[idx]
                chosen = [left, right, int(CUTS[idx])]
                best_cm = cm[idx]
    new_u, new_cuts = u.copy(), cuts.copy()
    new_u[group] = np.repeat(chosen[:2], 10)
    new_cuts[node] = chosen[2]
    selected = scores(v, margins(x, b, new_u) >= new_cuts, gains).argmax(1)
    report = summary(selected, y)
    np.testing.assert_array_equal(best_cm.sum(0), report["confusion_matrix"])
    return (w, t, b, new_u, new_cuts, gains), {
        "before": before,
        "after": chosen,
        "admissible": allowed,
        "candidates": len(tables[0]) * len(tables[1]) * len(CUTS),
        "grid": [[p for p, _ in table] for table in tables],
        "base": summary(base, y),
        "selected": report,
        "blocks_before": macro(old).tolist(),
        "blocks_after": macro(best_cm).tolist(),
        "block_sizes": old.sum((1, 2)).tolist(),
        "changed": int((base != selected).sum()),
    }


def verify_fixed(original, selected):
    for i, (before, after) in enumerate(zip(original, selected)):
        start = {3: 20, 4: 1}.get(i, 0)
        np.testing.assert_array_equal(before[start:], after[start:])


def calibrate(root):
    root.mkdir(parents=True, exist_ok=False)
    for r in RUNS:
        out = setup(root, r)
        x, y = load_data((MEM / r).parent / "ordinal", "cal")
        original = parameters(BASE / r)
        selected, log = tune(x, y, original)
        verify_fixed(original, selected)
        export(out, selected)
        model = read(out / "model.json")
        model.update(
            heating=log["after"][:2], heating_cut=log["after"][2], source=str(BASE / r)
        )
        dump(out / "model.json", model)
        dump(out / "calibration.json", log)
        print(
            r,
            log["before"],
            log["after"],
            log["admissible"],
            log["base"]["macro_f1"],
            log["selected"]["macro_f1"],
            flush=True,
        )


def verify(root, raw_dir):
    for r in RUNS:
        selected = parameters(root / r)
        verify_fixed(parameters(BASE / r), selected)
        evaluate(root, r, selected, raw_dir, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--stage", choices=["all", "evaluate", "report"], default="all")
    args = parser.parse_args()
    if args.stage == "all":
        calibrate(args.output)
    if args.stage != "report":
        verify(args.output, args.raw)
    from compare_selective_heating import compare

    compare(args.output)
