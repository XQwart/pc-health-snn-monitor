"""Evaluate the native skip + hidden graph and a paired no-hidden control."""

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_tree10 import select
from forecast_data import load_split
from hybrid10 import infer
from multitick_head import load_data
from native_classifier import runtime_env
from predict_hybrid10 import predict
from tree10 import decode, margins, tune_paths


def hidden(out, split):
    with np.load(out / f"{split}_hidden.npz") as z:
        return z["hidden"]


def batch(args):
    out, x = args
    return infer(ah.load_altai_spec(out / "tree.npz"), x)


def evaluate(fold, out, jobs):
    source = fold / "ordinal"
    w, t, _, cuts = select(source, out, expansion=hidden(out, "cal"))
    mem, labels = load_data(source, "cal")
    skip_cuts = tune_paths(margins(mem, w[:336], t), labels, cuts)
    run = json.loads((source / "run.json").read_text())
    results = {}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool:
        for split in ["cal", "val"] + (["test"] if fold.name == "f60" else []):
            m, y = load_data(source, split)
            if split == "val":
                n = temporal_stop(source)
                m, y = m[:n], y[:n]
            features = np.column_stack([m, hidden(out, split)])
            with np.load(source / f"{split}_events.npz") as z:
                ts = z["timestamps"][: len(y)]
            with np.load(fold / out.name / f"{split}_predictions.npz") as z:
                np.testing.assert_array_equal(ts, z["timestamps"])
                np.testing.assert_array_equal(y, z["y"])
            diff = margins(features, w, t)
            skip_diff = margins(m, w[:336], t)
            bits = diff >= cuts
            pred = np.concatenate(
                list(
                    pool.map(
                        batch,
                        [(out, features[i : i + 512]) for i in range(0, len(y), 512)],
                    )
                )
            )
            np.testing.assert_array_equal(pred, decode(bits))
            raw_count = 0
            if split != "cal":
                raw = load_split(
                    Path("data/train_test_20-03"), "train" if split == "val" else "test"
                )
                begin = run["split_rows"][split][0]
                raw_count = min(128, len(y))
                actual = predict(
                    out, raw.values[begin : begin + raw_count], raw.metrics
                )
                np.testing.assert_array_equal(actual, pred[:raw_count])
            predictions = {
                "expanded": pred,
                "zero_hidden": decode(skip_diff >= cuts),
                "retuned": decode(skip_diff >= skip_cuts),
            }
            np.savez_compressed(
                out / f"{split}_predictions.npz",
                timestamps=ts,
                y=y,
                bits=bits,
                margins=diff,
                **predictions,
            )
            results[split] = {name: summary(p, y) for name, p in predictions.items()}
            results[split].update(
                checked=len(y),
                raw_windows=raw_count,
                mismatches=0,
                skip_cuts=skip_cuts.tolist(),
            )
            print(out, split, results[split]["expanded"]["macro_f1"], flush=True)
    dump(out / "metrics.json", results)


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_EXP_ENV"):
        env["KNP_EXP_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    evaluate(args.fold, args.out, args.jobs)
