"""Replace only the Heating weights in the exported no-Hidden leader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from balanced_heating import ARCHIVE, EPOCHS, MEM, fit, schedule
from compare_dual_memory import read
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump, temporal_stop
from evaluate_tree10 import prepare_fold
from multitick_head import load_data
from run_selective_heating import BASE, parameters
from run_selective_low import evaluate, export
from run_soft_joint import quantized
from tree10 import margins


def validate_fit(root, r):
    out = root / r
    ref = ARCHIVE / r / "heating"
    folder = out / "heating"
    log = read(folder / "training.json")
    original = read(ref / "training.json")
    for k in ("seed", "fit_windows", "ticks", "fanin", "from_scratch"):
        if log[k] != original[k]:
            raise ValueError(f"{r}: training mismatch for {k}")
    with np.load(folder / "initial.npz") as a, np.load(ref / "initial.npz") as b:
        for key in ("weights", "head_mask"):
            np.testing.assert_array_equal(a[key], b[key])
    _, y = load_data((MEM / r).parent / "ordinal", "fit")
    with np.load(out / "sampling.npz") as z:
        plan = z["indices"]
    np.testing.assert_array_equal(plan, schedule(y))
    np.testing.assert_array_equal(np.unique(plan), np.arange(len(y)))
    np.testing.assert_array_equal(
        log["source_positive_counts"], original["positive_counts"]
    )
    if len(log["epochs"]) != EPOCHS:
        raise ValueError("incomplete fit")
    for row, idx in zip(log["epochs"], plan):
        if not (
            row["matched_relays"] and row["final_teacher_reset"] and row["changed"]
        ):
            raise ValueError("invalid STDP epoch")
        np.testing.assert_array_equal(
            row["positive_counts"], np.repeat([len(y) - len(y) // 2, len(y) // 2], 10)
        )
        if (y[idx] > 0).sum() != len(y) // 2:
            raise ValueError("wrong class ratio")
        if row["unique_windows"] != np.unique(idx).size:
            raise ValueError("inconsistent window count")
    return {
        "fit": len(y),
        "positive": int((y > 0).sum()),
        "sampled_positive": len(y) // 2,
        "unique_total": int(np.unique(plan).size),
        "unique_per_epoch": [row["unique_windows"] for row in log["epochs"]],
    }


def verify_fixed(before, after):
    for i, (old, new) in enumerate(zip(before, after)):
        if i == 2:
            old, new = old[:, 20:], new[:, 20:]
        np.testing.assert_array_equal(old, new)


def average_precision(y, margin):
    """Average precision for Heating, processing tied margins together."""
    _, group = np.unique(margin, return_inverse=True)
    total = np.bincount(group)[::-1]
    positive = np.bincount(group, weights=y >= 1)[::-1]
    return float(
        (positive * positive.cumsum() / total.cumsum()).sum() / max(1, positive.sum())
    )


def finish(root, r, raw_dir):
    out = root / r
    diag = validate_fit(root, r)
    epoch = read(ARCHIVE / r / "model.json")["nodes"]["heating"]["epoch"]
    old = parameters(BASE / r)
    w, t, b, u, cuts, gains = old
    np.testing.assert_array_equal(
        quantized(ARCHIVE / r / "heating", epoch)[:336], b[:, :20]
    )
    weights = b.copy()
    weights[:, :20] = quantized(out / "heating", epoch)[:336]
    export(out, (w, t, weights, u, cuts, gains))
    params = parameters(out)
    verify_fixed(old, params)
    diag.update(
        epoch=epoch, changed_weights=int((weights != b).sum()), source=str(BASE / r)
    )
    model = read(out / "model.json")
    model.update(heating_epoch=epoch, baseline=str(BASE / r), balanced=True)
    dump(out / "model.json", model)
    evaluate(root, r, params, raw_dir, False)
    src = (MEM / r).parent / "ordinal"
    for split in ["cal", "val"] + (["test"] if r.startswith("f60") else []):
        x, y = load_data(src, split)
        if split == "val":
            n = temporal_stop(src)
            x, y = x[:n], y[:n]
        stats = {}
        for name, head in [("baseline", b), ("balanced", weights)]:
            diff = margins(x, head[:, :20], u[:20])[:, 0]
            stats[name] = {
                "ap": average_precision(y, diff),
                "positive": int((diff >= cuts[0]).sum()),
            }
        diag[split] = stats
    dump(out / "balance.json", diag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--stage", choices=["all", "evaluate", "report"], default="all")
    args = parser.parse_args()
    root = args.output
    if args.stage == "all":
        root.mkdir(parents=True, exist_ok=False)
        for fold in ("f40", "f50", "f60"):
            prepare_fold(MEM / fold, root / fold)
        with ThreadPoolExecutor(args.jobs) as pool:
            for r, _ in zip(RUNS, pool.map(fit, [root / r for r in RUNS])):
                finish(root, r, args.raw)
    elif args.stage == "evaluate":
        for r in RUNS:
            finish(root, r, args.raw)
    from compare_balanced_heating import compare

    compare(root)


if __name__ == "__main__":
    main()
