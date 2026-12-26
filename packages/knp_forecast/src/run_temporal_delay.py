"""Fit delayed Dual readouts and verify raw-stream parity in KNP CPU."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from dual_memory import BASE
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import spike_counts
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from predict_hybrid10 import predict
from run_dual_memory import build
from soft10 import scores
from temporal_delay import COUNTS, DUAL, LAGS, WIDTH, delayed, fit, prepare
from tree10 import margins


def evaluate(out, raw_dir):
    src = out.parent / "ordinal"
    old = BASE / out.parent.name / "ordinal"
    model = json.loads((out / "model.json").read_text())
    model.update(lags_minutes=LAGS, fanin_by_lag=COUNTS, delay_graph="../delays.npz")
    dump(out / "model.json", model)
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
        x, y = load_data(src, split)
        mem, labels = load_data(DUAL / out.parent.name / "ordinal", split)
        np.testing.assert_array_equal(y, labels)
        np.testing.assert_array_equal(x, delayed(mem))
        with np.load(old / f"{split}_events.npz") as z:
            ts = z["timestamps"][: len(y)]
        v = votes(x, w, t)
        bits = margins(x, b, u) >= cuts
        silent = (v.sum(1) == 0) & (
            spike_counts(x.astype(np.int32) @ b, u, TICKS).sum(1) == 0
        )
        ref = scores(v, bits, gains).argmax(1)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = json.loads((old / "run.json").read_text())["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(raw.timestamps[rows], ts)
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(ah.load_altai_spec(out / "soft.npz"), x)
        np.testing.assert_array_equal(pred, ref)
        predictions = {"delay": pred}
        for key, lag in [("no_delay", None), ("no_1", 1), ("no_3", 3)]:
            control = x.copy()
            for j, minutes in enumerate(LAGS):
                if lag is None or minutes == lag:
                    control[:, j * WIDTH : (j + 1) * WIDTH] = mem
            predictions[key] = scores(
                votes(control, w, t), margins(control, b, u) >= cuts, gains
            ).argmax(1)
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            timestamps=ts,
            y=y,
            votes=v,
            bits=bits,
            silent=silent,
            **predictions,
        )
        results[split] = {k: summary(a, y) for k, a in predictions.items()}
        results[split].update(
            checked=len(y),
            raw_windows=len(y) if raw_dir else 0,
            mismatches=0,
            silent=int(silent.sum()),
            wta_silent=int((v.sum(1) == 0).sum()),
        )
        dump(out / "metrics.json", results)
        print(out, split, results[split]["delay"]["macro_f1"], flush=True)


def finish(out, raw_dir):
    build(out, lag_counts=COUNTS)
    evaluate(out, raw_dir)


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
        with ThreadPoolExecutor(args.jobs) as pool:
            jobs = []
            for r in RUNS:
                out = root / r
                if not out.parent.exists():
                    prepare(out.parent)
                jobs.append(pool.submit(fit, out))
            for r, job in zip(RUNS, jobs):
                job.result()
                finish(root / r, args.raw)
    elif args.stage == "evaluate":
        for r in RUNS:
            finish(root / r, args.raw)
    from compare_temporal_delay import compare

    compare(root)


if __name__ == "__main__":
    main()
