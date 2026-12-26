"""Calibrate global WTA and verify the native one-hot decision on held-out data."""

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_expansion256 import hidden
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_multitick import calibrate, make_spec, spike_counts
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import PAIRS, TICKS, infer
from multitick_head import load_data
from native_classifier import runtime_env
from predict_hybrid10 import predict


def graph_spec(w, t):
    head = make_spec(w, t, TICKS, partitioned=True)
    compare = ah.AltAIPopulationSpec("compare", 10, 1, 0)
    winner = ah.AltAIPopulationSpec("winner", 5, 1, 1 - np.arange(5))
    edges = [
        (10 * c + r, k, v)
        for k, (i, j) in enumerate(PAIRS)
        for c, v in [(i, -1), (j, 1)]
        for r in range(10)
    ]
    projections = list(head.projections)
    for delay in range(1, TICKS + 1):
        projections.append(
            ah.AltAIProjectionSpec(
                f"vote_{delay}", "head", "compare", *np.array(edges).T, delay=delay
            )
        )
    edges = [(k, c, v) for k, (i, j) in enumerate(PAIRS) for c, v in [(i, -1), (j, 1)]]
    projections.append(
        ah.AltAIProjectionSpec("unbeaten", "compare", "winner", *np.array(edges).T)
    )
    return ah.AltAINetworkSpec(
        head.n_inputs,
        [*head.populations, compare, winner],
        projections,
        "winner",
        output_delay_ticks=3,
    )


def votes(x, w, t):
    counts = spike_counts(x.astype(np.int32) @ w, t, TICKS)
    return counts.reshape(len(x), 5, 10).sum(2)


def candidate(source, out, epoch):
    m, y = load_data(source, "cal")
    x = np.column_stack([m, hidden(out, "cal")])
    with (
        np.load(out / "global/initial.npz") as a,
        np.load(out / f"global/epoch{epoch}.npz") as z,
    ):
        w, _ = quantize_head_weights(z["weights"], head_mask=a["head_mask"])
    t = calibrate(x, w, y, TICKS)
    score = summary(votes(x, w, t).argmax(1), y)["macro_f1"]
    np.savez_compressed(out / f"cal{epoch}.npz", weights=w, thresholds=t, score=score)
    print(out, epoch, score, flush=True)


def select(source, out):
    scores = []
    for i in range(1, 6):
        with np.load(out / f"cal{i}.npz") as z:
            scores.append(float(z["score"]))
    epoch = 1 + int(np.argmax(scores))
    with np.load(out / f"cal{epoch}.npz") as z:
        w, t = z["weights"], z["thresholds"]
    m, y = load_data(source, "cal")
    skip_t = calibrate(m, w[:336], y, TICKS)
    graph = graph_spec(w, t)
    audit = ah.audit_altai_network(graph)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise ValueError("quantization limits exceeded")
    for key in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
    ah.save_altai_spec(graph, out / "global.npz")
    dump(
        out / "model.json",
        {
            "selected_epoch": epoch,
            "cal_macro": scores,
            "thresholds": t[::10].tolist(),
            "skip_thresholds": skip_t[::10].tolist(),
            "top_two": out.name != "control",
            "audit": audit,
            "physical_altai_checked": False,
        },
    )
    return w, t, skip_t


def batch(args):
    out, x = args
    return infer(ah.load_altai_spec(out / "global.npz"), x)


def evaluate(fold, out, jobs, skip_raw=False):
    source = fold / "ordinal"
    w, t, skip_t = select(source, out)
    run = json.loads((source / "run.json").read_text())
    report = {}
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for split in ["val"] + (["test"] if fold.name == "f60" else []):
            mem, y = load_data(source, split)
            if split == "val":
                n = temporal_stop(source)
                mem, y = mem[:n], y[:n]
            with np.load(source / f"{split}_events.npz") as z:
                ts = z["timestamps"][: len(y)]
            x = np.column_stack([mem, hidden(out, split)])
            counts = votes(x, w, t)
            pred = np.concatenate(
                list(
                    pool.map(
                        batch, [(out, x[i : i + 512]) for i in range(0, len(y), 512)]
                    )
                )
            )
            np.testing.assert_array_equal(pred, counts.argmax(1))
            n = 0
            if not skip_raw:
                raw = load_split(
                    Path("data/train_test_20-03"), "train" if split == "val" else "test"
                )
                start = run["split_rows"][split][0]
                n = min(128, len(y))
                np.testing.assert_array_equal(
                    predict(out, raw.values[start : start + n], raw.metrics), pred[:n]
                )
            results = {
                "global_wta": pred,
                "zero_hidden": votes(mem, w[:336], t).argmax(1),
                "retuned": votes(mem, w[:336], skip_t).argmax(1),
            }
            np.savez_compressed(
                out / f"{split}_predictions.npz",
                timestamps=ts,
                y=y,
                votes=counts,
                **results,
            )
            report[split] = {name: summary(p, y) for name, p in results.items()}
            report[split].update(
                checked=len(y),
                raw_windows=n,
                mismatches=0,
                silent=int((counts.sum(1) == 0).sum()),
            )
            print(out, split, report[split]["global_wta"]["macro_f1"], flush=True)
    dump(out / "metrics.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--epoch", type=int, choices=range(1, 6))
    p.add_argument(
        "--skip-raw",
        action="store_true",
        help="Use saved memory spikes and omit raw telemetry parity check",
    )
    args = p.parse_args()
    if args.epoch:
        candidate(args.fold / "ordinal", args.out, args.epoch)
    else:
        env = runtime_env()
        if os.environ.get("LD_LIBRARY_PATH") != env[
            "LD_LIBRARY_PATH"
        ] and not os.environ.get("KNP_COMP_ENV"):
            env["KNP_COMP_ENV"] = "1"
            os.execve(sys.executable, [sys.executable, *sys.argv], env)
        evaluate(args.fold, args.out, args.jobs, args.skip_raw)
