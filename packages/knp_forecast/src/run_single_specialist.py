"""Fit the 64-neuron boundary specialist on the frozen Global WTA inputs."""

import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from evaluate_tree10 import prepare_fold
from expansion256 import initialize_head
from run_specialist_wta import BASE, MEM, features
from train_hybrid10 import train_teacher

GROUP = 32


def fit(out):
    seed = int(out.name.removeprefix("seed")) + 5000
    out.mkdir()
    shutil.copyfile(
        BASE / out.parent.name / out.name / "expansion.npz", out / "expansion.npz"
    )
    fit_boundary(out / "boundary", out, seed, 2 * GROUP)


def fit_boundary(folder, base, seed, width):
    """Train a binary head without changing its source Hidden or Global model."""
    x, y = features(base, "fit")
    keep = np.isin(y, [2, 3])
    teacher = y[keep, None] == np.repeat([2, 3], width // 2)
    train_teacher(
        MEM / base.parent.name / "ordinal",
        folder,
        seed,
        5,
        x[keep],
        teacher,
        init=initialize_head(seed, width),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--stage", choices=["all", "fit", "evaluate", "report"], default="all"
    )
    args = parser.parse_args()
    root = args.output
    if args.stage in ("all", "evaluate") and args.raw is None:
        parser.error("--raw is required for evaluation from telemetry")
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
        from single_specialist import evaluate

        for r in RUNS:
            evaluate(root, r, args.raw)
    from compare_single_specialist import compare

    compare(root)


if __name__ == "__main__":
    main()
