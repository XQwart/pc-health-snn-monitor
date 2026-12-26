"""Fit Soft Hierarchical WTA from scratch on dual-timescale KNP memory."""

import argparse
import json
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from dual_memory import BASE, SLOW, fit, prepare
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import calibrate, spike_counts
from evaluate_tree10 import select
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from predict_hybrid10 import predict
from soft10 import scores, soft_spec
from soft10 import select as fuse
from train_tree10 import NODES
from tree10 import margins


def validate_training(out, lag_counts=None):
    for name in ("global", *NODES):
        folder = out / name
        log = json.loads((folder / "training.json").read_text())
        if not (
            log["from_scratch"]
            and len(log["epochs"]) == 5
            and all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"Incomplete training in {folder}")
        base = BASE if name == "global" else Path("runs/tree10_full")
        ref = base / out.parent.name / out.name
        if name != "global":
            ref /= name
        with np.load(folder / "initial.npz") as z, np.load(ref / "initial.npz") as old:
            for key in ("weights", "head_mask"):
                values = z[key]
                if lag_counts is not None:
                    banks = values.reshape(len(lag_counts), *old[key].shape)
                    if key == "head_mask":
                        for bank, count in zip(banks, lag_counts):
                            np.testing.assert_array_equal(bank.sum(0), count)
                    values = banks.sum(0)
                np.testing.assert_array_equal(values, old[key])


def build(out, *, calibration_source=None, lag_counts=None):
    validate_training(out, lag_counts)
    src = calibration_source or out.parent / "ordinal"
    x, y = load_data(src, "cal")
    folder = out / "global"
    with np.load(folder / "initial.npz") as z:
        mask = z["head_mask"]
    vals = []
    for i in range(1, 6):
        with np.load(folder / f"epoch{i}.npz") as z:
            w, _ = quantize_head_weights(z["weights"], head_mask=mask)
        t = calibrate(x, w, y, TICKS)
        value = summary(votes(x, w, t).argmax(1), y)["macro_f1"]
        if not vals or value > max(vals):
            best = i, w, t
        vals.append(value)
    epoch, w, t = best
    b, u, _, cuts = select(src, out, partitioned=lag_counts is not None)
    model = json.loads((out / "model.json").read_text())
    gains, grid = fuse(votes(x, w, t), margins(x, b, u) >= cuts, y)
    graph = soft_spec(
        np.column_stack([w, b]),
        np.r_[t, u],
        cuts,
        gains,
        partitioned=lag_counts is not None,
    )
    audit = ah.audit_altai_network(graph)
    if not (audit["within_4_unique_weights"] and audit["within_8bit_weights"]):
        raise ValueError("invalid quantization")
    for key in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=13)
    ah.save_altai_spec(graph, out / "soft.npz")
    np.savez_compressed(out / "global_parameters.npz", weights=w, thresholds=t)
    model.update(
        audit=audit, gains=gains, cal_macro=max(grid), wta_epoch=epoch, wta_cal=vals
    )
    dump(out / "model.json", model)
    print(out, "cal", max(grid), flush=True)


def evaluate(out, raw_dir):
    src = out.parent / "ordinal"
    old = BASE / out.parent.name / "ordinal"
    gains = json.loads((out / "model.json").read_text())["gains"]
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
        orig, labels = load_data(old, split)
        np.testing.assert_array_equal(y, labels[: len(y)])
        np.testing.assert_array_equal(x[:, ~SLOW], orig[: len(y), ~SLOW])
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
        predictions = {"dual": pred}
        for key, data in [
            ("original", orig[: len(y)]),
            ("fast_only", x * (~SLOW)),
            ("slow_only", x * SLOW),
        ]:
            predictions[key] = scores(
                votes(data, w, t), margins(data, b, u) >= cuts, gains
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
        print(out, split, results[split]["dual"]["macro_f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument(
        "--stage", choices=["all", "fit", "evaluate", "report"], default="all"
    )
    args = parser.parse_args()
    root = args.output
    if args.stage == "all":
        if not args.raw:
            parser.error("--raw is required to rebuild the memory streams")
        root.mkdir(parents=True, exist_ok=False)
    for r in RUNS:
        out = root / r
        if args.stage == "all" and not out.parent.exists():
            prepare(out.parent, args.raw)
        if args.stage in ("all", "fit"):
            if out.exists():
                raise FileExistsError(out)
            fit(out)
        if args.stage != "report":
            build(out)
            evaluate(out, args.raw)
    from compare_dual_memory import compare

    compare(root)
