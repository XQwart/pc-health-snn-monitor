"""Run five native KNP fits, using previous memory streams and split boundaries."""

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
        run("expansion256.py", *params, "--seed", int(r[-1]), "--stage", "hidden")
        run("hidden256.py", *params)
        run("expansion256.py", *params, "--seed", int(r[-1]), "--stage", "tree")
        run("evaluate_expansion256.py", "--fold", fold, "--out", out, "--jobs", jobs)
    run("compare_expansion256.py", "--output", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    main(args.output, args.jobs)
