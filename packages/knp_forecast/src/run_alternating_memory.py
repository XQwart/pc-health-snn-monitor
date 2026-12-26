"""Train with alternating memory streams and export a single original-memory graph."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
from alternating_memory import BASE, fit, streams
from compare_tree10 import RUNS
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import spike_counts
from evaluate_tree10 import prepare_fold
from forecast_data import load_split
from hybrid10 import TICKS, infer
from predict_hybrid10 import predict
from run_dual_memory import build
from soft10 import scores
from train_tree10 import NODES
from tree10 import margins


def check_schedule(out):
    for name in ("global", *NODES):
        log = json.loads((out / name / "training.json").read_text())
        if [row["memory"] for row in log["epochs"]] != [
            "original",
            "dual",
            "original",
            "dual",
            "original",
        ]:
            raise ValueError(f"Incorrect schedule in {out / name}")
        base = (
            BASE / out.parent.name / out.name
            if name == "global"
            else Path("runs/tree10_full") / out.parent.name / out.name / name
        )
        with (
            np.load(out / name / "epoch1.npz") as z,
            np.load(base / "epoch1.npz") as old,
        ):
            np.testing.assert_array_equal(z["weights"], old["weights"])


def evaluate(out, raw_dir):
    src = BASE / out.parent.name / "ordinal"
    check_schedule(out)
    build(out, calibration_source=src)
    model = json.loads((out / "model.json").read_text())
    gains = model["gains"]
    with (
        np.load(out / "global_parameters.npz") as g,
        np.load(out / "parameters.npz") as p,
    ):
        w, t, b, u, cuts = (
            g["weights"],
            g["thresholds"],
            p["weights"],
            p["thresholds"],
            p["cuts"],
        )
    results = {}
    for split in ["val"] + (["test"] if out.parent.name == "f60" else []):
        x, d, y = streams(out.parent.name, split)
        with np.load(src / f"{split}_events.npz") as z:
            ts = z["timestamps"][: len(y)]
        v = votes(x, w, t)
        bits = margins(x, b, u) >= cuts
        silent = (v.sum(1) == 0) & (
            spike_counts(x.astype(np.int32) @ b, u, TICKS).sum(1) == 0
        )
        ref = scores(v, bits, gains).argmax(1)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = json.loads((src / "run.json").read_text())["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(raw.timestamps[rows], ts)
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(ah.load_altai_spec(out / "soft.npz"), x)
        np.testing.assert_array_equal(pred, ref)
        swapped = scores(votes(d, w, t), margins(d, b, u) >= cuts, gains).argmax(1)
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            timestamps=ts,
            y=y,
            votes=v,
            bits=bits,
            silent=silent,
            alternating=pred,
            swapped=swapped,
        )
        results[split] = {
            "alternating": summary(pred, y),
            "swapped": summary(swapped, y),
            "checked": len(y),
            "raw_windows": len(y) if raw_dir else 0,
            "mismatches": 0,
            "silent": int(silent.sum()),
            "wta_silent": int((v.sum(1) == 0).sum()),
        }
        dump(out / "metrics.json", results)
        print(out, split, results[split]["alternating"]["macro_f1"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--stage", choices=["all", "evaluate", "report"], default="all")
    args = parser.parse_args()
    root = args.output
    if args.stage == "all":
        root.mkdir(parents=True, exist_ok=False)
        for fold in ["f40", "f50", "f60"]:
            prepare_fold(BASE / fold, root / fold)
        with ThreadPoolExecutor(args.jobs) as pool:
            for r, _ in zip(RUNS, pool.map(fit, [root / r for r in RUNS])):
                evaluate(root / r, args.raw)
    elif args.stage == "evaluate":
        for r in RUNS:
            evaluate(root / r, args.raw)
    from compare_alternating_memory import compare

    compare(root)


if __name__ == "__main__":
    main()
