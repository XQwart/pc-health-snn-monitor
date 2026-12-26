"""Calibrate on saved KNP branches and verify the full spiking graph on held-out windows."""

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump, summary
from evaluate_tree10 import prepare_fold
from hybrid10 import infer
from multitick_head import load_data
from native_classifier import runtime_env
from soft10 import GRID, scores, select, soft_spec


def paired(base, tree, split):
    with (
        np.load(base / f"{split}_predictions.npz") as x,
        np.load(tree / f"{split}_predictions.npz") as z,
    ):
        for k in ("timestamps", "y"):
            np.testing.assert_array_equal(x[k], z[k])
        return {
            k: x[k] for k in ("timestamps", "y", "ordinal", "wta", "hybrid", "votes")
        } | {"tree": z["tree"], "bits": z["bits"]}


def build(base, tree, out):
    out.mkdir(parents=True, exist_ok=False)
    data = paired(base, tree, "cal")
    gains, values = select(data["votes"], data["bits"], data["y"])
    epoch = json.loads((base / "model.json").read_text())["selection"]["epoch"]
    with np.load(base / f"cal{epoch}.npz") as x, np.load(tree / "parameters.npz") as z:
        graph = soft_spec(
            np.column_stack([x["weights"], z["weights"]]),
            np.r_[x["thresholds"], z["thresholds"]],
            z["cuts"],
            gains,
        )
    audit = ah.audit_altai_network(graph)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise ValueError("quantization limits exceeded")
    for k in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(k, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=13)
    ah.save_altai_spec(graph, out / "soft.npz")
    dump(
        out / "model.json",
        {
            "gains": gains,
            "cal_macro": max(values),
            "wta_epoch": epoch,
            "audit": audit,
            "physical_altai_checked": False,
        },
    )
    dump(out / "calibration.json", {"grid": GRID, "macro_f1": values})
    print(out, gains, max(values), flush=True)


def check(args):
    base, tree, out, split, start, end = args
    data = paired(base, tree, split)
    mem, y = load_data(base.parent / "ordinal", split)
    np.testing.assert_array_equal(y[start:end], data["y"][start:end])
    graph = ah.load_altai_spec(out / "soft.npz")
    gains = json.loads((out / "model.json").read_text())["gains"]
    expected = scores(data["votes"][start:end], data["bits"][start:end], gains).argmax(
        1
    )
    actual = infer(graph, mem[start:end])
    np.testing.assert_array_equal(actual, expected)
    return out, split, start, actual


def main(root, baseline, trees, jobs):
    root.mkdir(parents=True, exist_ok=False)
    tasks = []
    records = {}
    for run in RUNS:
        base, tree, out = baseline / run, trees / run, root / run
        if not out.parent.exists():
            prepare_fold(base.parent, out.parent)
        build(base, tree, out)
        for split in ["val", "test"] if run.startswith("f60") else ["val"]:
            data = paired(base, tree, split)
            n = len(data["y"])
            records[out, split] = data | {"soft": np.full(n, -1, int)}
            tasks.extend(
                (base, tree, out, split, start, min(n, start + 512))
                for start in range(0, n, 512)
            )
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for out, split, start, pred in pool.map(check, tasks):
            data = records[out, split]
            data["soft"][start : start + len(pred)] = pred
            if (data["soft"] >= 0).all():
                np.savez_compressed(out / f"{split}_predictions.npz", **data)
                metrics = summary(data["soft"], data["y"])
                dump(out / f"{split}_metrics.json", metrics | {"mismatches": 0})
                print("verified", out, split, metrics["macro_f1"], flush=True)
    from compare_soft10 import compare

    compare(root)


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_SOFT_ENV"):
        env["KNP_SOFT_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=Path("runs/hybrid10_full"))
    p.add_argument("--trees", type=Path, default=Path("runs/tree10_full"))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    main(args.output, args.baseline, args.trees, args.jobs)
