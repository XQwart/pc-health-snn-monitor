"""Repeat the tree comparison using the frozen hybrid10 memory and splits."""

import argparse
from pathlib import Path

from evaluate_tree10 import prepare_fold
from run_hybrid10 import run


def main(baseline, root):
    root.mkdir(parents=True, exist_ok=False)
    for fit in (40, 50, 60):
        fold = baseline / f"f{fit}"
        dest = root / fold.name
        prepare_fold(fold, dest)
        for seed in range(3 if fit == 60 else 1):
            out = dest / f"seed{seed}"
            run(
                "train_tree10.py",
                "--source",
                fold / "ordinal",
                "--out",
                out,
                "--seed",
                seed,
            )
            run("evaluate_tree10.py", "--fold", fold, "--out", out)
    run("compare_tree10.py", "--baseline", baseline, "--output", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, default=Path("runs/hybrid10_full"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main(args.baseline, args.output)
