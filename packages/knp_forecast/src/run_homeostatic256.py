"""Repeat the five native homeostatic fits and verify the exported WTA."""

import argparse
from pathlib import Path

from compare_tree10 import RUNS
from evaluate_tree10 import prepare_fold
from run_hybrid10 import run


def main(root, jobs):
    root.mkdir(parents=True, exist_ok=False)
    for r in RUNS:
        out = root / r
        fold = Path("runs/hybrid10_full") / out.parent.name
        if not out.parent.exists():
            prepare_fold(fold, out.parent)
        params = ["--source", fold / "ordinal", "--out", out]
        seed = int(r[-1])
        run("homeostatic256.py", *params, "--seed", seed)
        run("hidden256.py", *params)
        run("competitive256.py", *params, "--seed", seed, "--stage", "global")
        evaluation = ["--fold", fold, "--out", out]
        for epoch in range(1, 6):
            run("evaluate_competitive256.py", *evaluation, "--epoch", epoch)
        run("evaluate_competitive256.py", *evaluation, "--jobs", jobs)
    run("compare_homeostatic256.py", "--output", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    main(args.output, args.jobs)
