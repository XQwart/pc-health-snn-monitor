"""Cross ten fresh specialist initializations with the five fixed Global fits."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from compare_tree10 import RUNS
from run_single_specialist import fit_boundary
from run_specialist_wta import BASE

SEEDS = range(5003, 5013)
WIDTHS = (20, 64)


def location(root, seed, r, width):
    return root / f"init{seed}" / r / f"a{width}"


def fit(job):
    _root, seed, r, width = job
    fit_boundary(location(*job), BASE / r, seed, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--stage", choices=["all", "fit", "evaluate", "report"], default="all"
    )
    args = parser.parse_args()
    root = args.output
    if args.stage in ("all", "fit"):
        root.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            list(pool.map(fit, product([root], SEEDS, RUNS, WIDTHS)))
    if args.stage == "fit":
        return
    if args.stage in ("all", "evaluate"):
        from evaluate_specialist_seeds import evaluate

        evaluate(root)
    from compare_specialist_seeds import compare

    compare(root)


if __name__ == "__main__":
    main()
