"""Calibrate on cal, export and verify native ON/OFF predictions and activity."""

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
from evaluate_multitick import present
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import infer
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND, decode_ordinal, runtime_env
from onoff8 import activity, calibrate, difference, spec, votes
from predict_hybrid10 import predict
from train_hybrid10 import TICKS


def select(source, out):
    memory, y = load_data(source, "cal")
    log = json.loads((out / "training.json").read_text())
    if len(log["epochs"]) != 5 or not log["from_scratch"]:
        raise ValueError("expected five native training epochs")
    with np.load(out / "initial.npz") as data:
        mask = data["head_mask"]
    best = -1
    history = []
    for entry in log["epochs"]:
        epoch = entry["epoch"]
        with np.load(out / f"epoch{epoch}.npz") as z:
            w, _ = quantize_head_weights(z["weights"], head_mask=mask)
        t, initial, cuts, on_cuts, counts = calibrate(memory, w, y)
        score = summary(decode_ordinal(difference(counts) >= cuts), y)["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "cal_macro": score,
                "cuts": cuts.tolist(),
                "initial": initial.tolist(),
                "thresholds": t[::8].tolist(),
                "activity": activity(counts, cuts),
            }
        )
        if score > best:
            best = score
            selected = epoch, w, t, cuts, on_cuts
    epoch, w, t, cuts, on_cuts = selected
    graph = spec(w, t, cuts)
    audit = ah.audit_altai_network(graph)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise ValueError("quantization limits exceeded")
    for key in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
    ah.save_altai_spec(graph, out / "onoff.npz")
    np.savez_compressed(
        out / "parameters.npz", weights=w, thresholds=t, cuts=cuts, on_cuts=on_cuts
    )
    dump(
        out / "model.json",
        {
            "selected_epoch": epoch,
            "calibration": history,
            "audit": audit,
            "physical_altai_checked": False,
            "pair_order": ["OFF", "ON"],
            "neurons_per_group": 8,
        },
    )
    print("selected", out, epoch, best, flush=True)
    return w, t, cuts, on_cuts


def native_batch(args):
    out, batch = args
    return infer(ah.load_altai_spec(out / "onoff.npz"), batch)


def raw_check(source, out, split, mem, counts, pred):
    graph = ah.load_altai_spec(out / "onoff.npz")
    head = ah.AltAINetworkSpec(
        graph.n_inputs, [graph.populations[0]], [graph.projections[0]], "head", 1
    )
    n = min(128, len(mem))
    x = present(mem[:n], head.n_inputs, TICKS)
    spikes = ah.run_knp_altai_network(
        head, x, backend_path=str(DEFAULT_BACKEND)
    ).reshape(n, TICKS + 1, 64)
    if spikes[:, -1].any():
        raise ValueError("reset spikes")
    actual = spikes[:, :TICKS].reshape(n, TICKS, 4, 2, 8).sum((1, 4))
    np.testing.assert_array_equal(actual, counts[:n])
    if split != "cal":
        raw = load_split(
            Path("data/train_test_20-03"), "train" if split == "val" else "test"
        )
        start = json.loads((source / "run.json").read_text())["split_rows"][split][0]
        np.testing.assert_array_equal(
            predict(out, raw.values[start : start + n], raw.metrics), pred[:n]
        )
    return n


def evaluate(fold, out, jobs):
    source = fold / "ordinal"
    w, t, cuts, on_cuts = select(source, out)
    report = {}
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for split in ["cal", "val"] + (["test"] if fold.name == "f60" else []):
            memory, y = load_data(source, split)
            if split == "val":
                end = temporal_stop(source)
                memory, y = memory[:end], y[:end]
            with np.load(source / f"{split}_events.npz") as z:
                ts = z["timestamps"][: len(y)]
            counts = votes(memory, w, t)
            bits = difference(counts) >= cuts
            expected = decode_ordinal(bits)
            on_only = decode_ordinal(counts[:, :, 1] >= on_cuts)
            pred = np.concatenate(
                list(
                    pool.map(
                        native_batch,
                        [(out, memory[i : i + 512]) for i in range(0, len(y), 512)],
                    )
                )
            )
            np.testing.assert_array_equal(pred, expected)
            n = raw_check(source, out, split, memory, counts, pred)
            np.savez_compressed(
                out / f"{split}_predictions.npz",
                timestamps=ts,
                y=y,
                onoff=pred,
                on_only=on_only,
                counts=counts,
                bits=bits,
            )
            report[split] = {
                "onoff": summary(pred, y),
                "on_only": summary(on_only, y),
                "activity": activity(counts, cuts),
                "mismatches": 0,
                "checked": len(y),
                "checked_vote_windows": n,
                "raw_windows": n if split != "cal" else 0,
            }
            print(out, split, report[split]["onoff"]["macro_f1"], flush=True)
    dump(out / "metrics.json", report)


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_ONOFF_ENV"):
        env["KNP_ONOFF_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    evaluate(args.fold, args.out, args.jobs)
