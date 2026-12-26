"""Select binary KNP readouts on calibration data, export and verify the tree."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_hybrid10 import dump, summary, temporal_stop
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import infer
from multitick_head import load_data
from native_classifier import runtime_env
from predict_hybrid10 import predict
from train_tree10 import NODES, targets
from tree10 import calibrate_node, decode, margins, tree_spec, tune_paths


def prepare_fold(fold, dest):
    (dest / "ordinal").mkdir(parents=True, exist_ok=True)
    for rel in ["memory.npz", "ordinal/encoder.json", "ordinal/target_definition.json"]:
        shutil.copyfile(fold / rel, dest / rel)


def select_node(folder, memory, positive):
    log = json.loads((folder / "training.json").read_text())
    with np.load(folder / "initial.npz") as z:
        mask = z["head_mask"]
    scores = []
    for row in log["epochs"]:
        epoch = row["epoch"]
        with np.load(folder / f"epoch{epoch}.npz") as z:
            w, _ = quantize_head_weights(z["weights"], head_mask=mask)
        score, t, cut = calibrate_node(memory, w, positive)
        if not scores or score > max(scores):
            selected = (epoch, w, t, cut)
        scores.append(score)
    epoch, w, t, cut = selected
    return (
        w,
        t,
        cut,
        {
            "epoch": epoch,
            "conditional_cal_macro": scores,
            "fit": log["fit_windows"],
            "cal": len(positive),
            "cal_positive": int(positive.sum()),
        },
    )


def select(source, out, *, expansion=None, partitioned=False):
    memory, y = load_data(source, "cal")
    if expansion is not None:
        memory = np.column_stack([memory, expansion])
    parts = [
        select_node(out / name, memory[keep], positive[keep])
        for name, (keep, positive) in zip(NODES, targets(y))
    ]
    w = np.column_stack([p[0] for p in parts])
    t = np.concatenate([p[1] for p in parts])
    initial = np.array([p[2] for p in parts])
    diff = margins(memory, w, t)
    cuts = tune_paths(diff, y, initial)
    graph = tree_spec(w, t, cuts, partitioned=partitioned or expansion is not None)
    audit = ah.audit_altai_network(graph)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise RuntimeError("quantization budget exceeded")
    for k in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(k, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
    ah.save_altai_spec(graph, out / "tree.npz")
    extra = {"expansion_graph": "expansion.npz"} if expansion is not None else {}
    np.savez_compressed(
        out / "parameters.npz", weights=w, thresholds=t, cuts=cuts, initial_cuts=initial
    )
    dump(
        out / "model.json",
        {
            "nodes": {name: p[3] for name, p in zip(NODES, parts)},
            **extra,
            "initial_cuts": initial.tolist(),
            "cuts": cuts.tolist(),
            "audit": audit,
            "memory_graph": "../memory.npz",
            "physical_altai_checked": False,
        },
    )
    return w, t, initial, cuts


def evaluate(fold, out):
    source = fold / "ordinal"
    w, t, initial, cuts = select(source, out)
    graph = ah.load_altai_spec(out / "tree.npz")
    run = json.loads((source / "run.json").read_text())
    scores = {}
    for split in ["cal", "val"] + (["test"] if fold.name == "f60" else []):
        memory, y = load_data(source, split)
        if split == "val":
            n = temporal_stop(source)
            memory, y = memory[:n], y[:n]
        diff = margins(memory, w, t)
        bits = diff >= cuts
        pred = infer(graph, memory)
        np.testing.assert_array_equal(pred, decode(bits))
        with np.load(source / f"{split}_events.npz") as z:
            ts = z["timestamps"][: len(y)]
        with np.load(fold / out.name / f"{split}_predictions.npz") as z:
            np.testing.assert_array_equal(ts, z["timestamps"])
            np.testing.assert_array_equal(y, z["y"])
        raw_count = 0
        if split != "cal":
            raw = load_split(
                Path("data/train_test_20-03"), "train" if split == "val" else "test"
            )
            start = run["split_rows"][split][0]
            raw_count = min(128, len(y))
            actual = predict(out, raw.values[start : start + raw_count], raw.metrics)
            np.testing.assert_array_equal(actual, pred[:raw_count])
        conditional = decode(diff >= initial)
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            timestamps=ts,
            y=y,
            tree=pred,
            bits=bits,
            margins=diff,
            conditional=conditional,
        )
        scores[split] = {
            "tree": summary(pred, y),
            "conditional": summary(conditional, y),
            "checked": len(y),
            "raw_windows": raw_count,
            "mismatches": 0,
        }
        print(out, split, scores[split]["tree"]["macro_f1"], flush=True)
    dump(out / "metrics.json", scores)


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_TREE_ENV"):
        env["KNP_TREE_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    evaluate(args.fold, args.out)
