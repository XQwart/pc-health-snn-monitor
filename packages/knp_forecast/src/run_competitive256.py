"""Repeat the paired Top-2 and full reward runs from existing memory features."""

import argparse
import shutil
from pathlib import Path

from compare_tree10 import RUNS
from evaluate_tree10 import prepare_fold
from run_hybrid10 import run


def main(root, jobs):
    root.mkdir(parents=True, exist_ok=False)
    for r in RUNS:
        fold = Path("runs/hybrid10_full") / Path(r).parent
        dest = root / fold.name
        if not dest.exists():
            prepare_fold(fold, dest)
        seed = int(r[-1])
        for name in ["control", "seed0"] if seed == 0 else [f"seed{seed}"]:
            out = dest / name
            out.mkdir()
            params = ["--source", fold / "ordinal", "--out", out]
            if name == "control":
                src = Path("runs/expansion256_full") / r
                for f in [
                    *src.glob("*_hidden.npz"),
                    src / "features.json",
                    src / "expansion.npz",
                ]:
                    shutil.copyfile(f, out / f.name)
            else:
                run("competitive256.py", *params, "--seed", seed, "--stage", "hidden")
                run("hidden256.py", *params)
            run("competitive256.py", *params, "--seed", seed, "--stage", "global")
            evaluation = ["--fold", fold, "--out", out]
            for epoch in range(1, 6):
                run("evaluate_competitive256.py", *evaluation, "--epoch", epoch)
            run("evaluate_competitive256.py", *evaluation, "--jobs", jobs)
    run("compare_competitive256.py", "--output", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    main(args.output, args.jobs)
