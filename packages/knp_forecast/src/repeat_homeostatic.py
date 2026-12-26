"""Fresh unprojected KNP fits for an independent audit of the published scores."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_tree10 import RUNS
from competitive256 import train
from evaluate_competitive256 import candidate
from evaluate_tree10 import prepare_fold
from hidden256 import export
from homeostatic256 import train_hidden
from run_epoch_quantized import MEM, evaluate


def fit(out):
    seed = int(out.name.removeprefix("seed"))
    source = MEM / out.parent.name / "ordinal"
    out.mkdir()
    train_hidden(source, out, seed, quantize_between_epochs=False)
    export(source, out)
    train(source, out, seed, "global", quantize_between_epochs=False)
    for epoch in range(1, 6):
        candidate(source, out, epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--stage", choices=["all", "fit", "inputs", "evaluate", "report"], default="all"
    )
    args = parser.parse_args()
    root = args.output
    if args.stage in ("all", "fit"):
        root.mkdir(parents=True, exist_ok=False)
        for fold in ["f40", "f50", "f60"]:
            prepare_fold(MEM / fold, root / fold)
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            list(pool.map(fit, [root / r for r in RUNS]))
    if args.stage == "fit":
        return
    if args.stage in ("all", "inputs"):
        from audit_homeostatic_inputs import check_inputs

        check_inputs(root, args.raw)
        if args.stage == "inputs":
            return
    if args.stage in ("all", "evaluate"):
        for r in RUNS:
            evaluate(root, r, args.raw)
    from audit_homeostatic import compare

    compare(root, args.raw)


if __name__ == "__main__":
    main()
