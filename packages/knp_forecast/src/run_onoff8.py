"""Reproduce ON/OFF training and comparison in a fresh directory."""

import argparse
from pathlib import Path

from compare_onoff8 import compare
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
        run(
            "train_onoff8.py",
            "--source",
            fold / "ordinal",
            "--out",
            out,
            "--seed",
            int(r[-1]),
        )
        run("evaluate_onoff8.py", "--fold", fold, "--out", out, "--jobs", jobs)
    compare(root, Path("runs/soft10_full"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    main(args.output, args.jobs)
