"""Reproduce a five-epoch KNP experiment. Use a new directory for each run."""

import argparse
import subprocess
import sys
from pathlib import Path

from native_classifier import runtime_env

SRC = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run(
        [sys.executable, str(SRC / script), *map(str, args)],
        check=True,
        env=runtime_env(),
    )


def run_fold(root, fit):
    fold = root / f"f{fit}"
    fold.mkdir(parents=True, exist_ok=False)
    ordinal = fold / "ordinal"
    run(
        "train_native_classifier.py",
        "--stage",
        2,
        "--fit-fraction",
        fit / 100,
        "--val-fraction",
        (80 - fit) / 100,
        "--epochs",
        5,
        "--output",
        ordinal,
    )
    run("export_native_altai.py", "--run", ordinal)
    run("evaluate_hybrid10.py", "--fold", fold, "--memory")
    for seed in [0, 1, 2] if fit == 60 else [0]:
        params = ["--fold", fold, "--seed", seed]
        run("train_hybrid10.py", *params, "--epochs", 5)
        for epoch in range(1, 6):
            run("evaluate_hybrid10.py", *params, "--epoch", epoch)
        run("evaluate_hybrid10.py", *params)
        run("verify_hybrid10.py", "--model", fold / f"seed{seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--fit", type=int, choices=[40, 50, 60], help="one fold only, default all three"
    )
    args = p.parse_args()
    for fraction in [args.fit] if args.fit else [40, 50, 60]:
        run_fold(args.output, fraction)
