"""Fit two KNP specialists on the frozen Homeostatic Hidden + Global WTA."""

import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from evaluate_expansion256 import hidden
from evaluate_tree10 import prepare_fold
from expansion256 import initialize_head
from multitick_head import load_data
from run_epoch_quantized import MEM
from train_hybrid10 import train_teacher

BASE = Path("runs/homeostatic_repeat_full")
EXPERTS = ("boundary", "extreme")


def targets(y):
    return ((np.isin(y, [2, 3]), y == 3), (y >= 0, y == 4))


def features(out, split):
    src = MEM / out.parent.name / "ordinal"
    m, y = load_data(src, split)
    h = hidden(BASE / out.parent.name / out.name, split)
    return np.column_stack([m[: len(h)], h]), y[: len(h)]


def fit(out):
    seed = int(out.name.removeprefix("seed"))
    source = MEM / out.parent.name / "ordinal"
    out.mkdir()
    shutil.copyfile(
        BASE / out.parent.name / out.name / "expansion.npz", out / "expansion.npz"
    )
    x, y = features(out, "fit")
    for i, (name, (keep, positive)) in enumerate(zip(EXPERTS, targets(y))):
        node_seed = seed + 1000 * (i + 5)
        teacher = positive[keep, None] == (np.arange(20) >= 10)
        train_teacher(
            source,
            out / name,
            node_seed,
            5,
            x[keep],
            teacher,
            init=initialize_head(node_seed),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="telemetry for all/evaluate")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--stage", choices=["all", "fit", "evaluate", "report"], default="all"
    )
    args = parser.parse_args()
    if args.stage in ("all", "evaluate") and args.raw is None:
        parser.error("--raw is required for evaluation from telemetry")
    root = args.output
    if args.stage in ("all", "fit"):
        root.mkdir(parents=True, exist_ok=False)
        for fold in ["f40", "f50", "f60"]:
            prepare_fold(BASE / fold, root / fold)
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            list(pool.map(fit, [root / r for r in RUNS]))
    if args.stage == "fit":
        return
    if args.stage in ("all", "evaluate"):
        from specialist_wta import evaluate

        for r in RUNS:
            evaluate(root, r, args.raw)
    from compare_specialist_wta import compare

    compare(root)


if __name__ == "__main__":
    main()
