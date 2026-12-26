"""Reproduce the no-Hidden leader, then tune the two Low thresholds on cal."""

import argparse
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from compare_tree10 import RUNS
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_multitick import spike_counts
from evaluate_tree10 import prepare_fold
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from predict_hybrid10 import predict
from soft10 import scores, soft_spec
from tree10 import margins

BASE = Path("runs/homeosoft256_full")
MEM = Path("runs/hybrid10_full")
LOW = slice(40, 60)


def parameters(r):
    old = BASE / r
    model = read(old / "model.json")
    with (
        np.load(old / f"cal{model['global_epoch']}.npz") as g,
        np.load(old / "parameters.npz") as p,
    ):
        w = g["weights"][:336]
        b = p["weights"][:336]
        u = p["thresholds"]
    return (
        w,
        np.array(model["skip_thresholds"]),
        b,
        u,
        np.array(model["skip_cuts"]),
        model["skip_gains"],
    )


def export(out, params):
    w, t, b, u, cuts, gains = params
    graph = soft_spec(np.column_stack([w, b]), np.r_[t, u], cuts, gains)
    audit = ah.audit_altai_network(graph)
    if not (audit["within_4_unique_weights"] and audit["within_8bit_weights"]):
        raise ValueError("invalid quantization")
    for k in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(k, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=13)
    ah.save_altai_spec(graph, out / "soft.npz")
    np.savez_compressed(
        out / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts, gains=gains
    )
    dump(
        out / "model.json",
        {
            "hidden_at_inference": False,
            "low": u[LOW][::10].tolist(),
            "audit": audit,
            "physical_altai_checked": False,
        },
    )


def evaluate(root, r, params, raw_dir, baseline):
    out = root / r
    src = (MEM / r).parent / "ordinal"
    w, t, b, u, cuts, gains = params
    results = {}
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        x, y = load_data(src, split)
        if split == "val":
            n = temporal_stop(src)
            x, y = x[:n], y[:n]
        file = f"{split}_predictions.npz"
        with np.load(src / f"{split}_events.npz") as z, np.load(BASE / r / file) as old:
            ts = z["timestamps"][: len(y)]
            np.testing.assert_array_equal(ts, old["timestamps"])
            np.testing.assert_array_equal(y, old["y"])
            ref = old["retuned"]
        v = votes(x, w, t)
        bits = margins(x, b, u) >= cuts
        expected = scores(v, bits, gains).argmax(1)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = read(src / "run.json")["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(raw.timestamps[rows], ts)
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(ah.load_altai_spec(out / "soft.npz"), x)
        np.testing.assert_array_equal(pred, expected)
        if baseline:
            np.testing.assert_array_equal(pred, ref)
        silent = (v.sum(1) == 0) & (
            spike_counts(x.astype(np.int32) @ b, u, TICKS).sum(1) == 0
        )
        np.savez_compressed(
            out / file, timestamps=ts, y=y, pred=pred, votes=v, bits=bits, silent=silent
        )
        results[split] = summary(pred, y) | {
            "changed": int((pred != ref).sum()),
            "silent": int(silent.sum()),
            "checked": len(y),
            "raw_windows": len(y) if raw_dir else 0,
            "mismatches": 0,
        }
        dump(out / "metrics.json", results)
        print(
            out,
            split,
            results[split]["macro_f1"],
            results[split]["changed"],
            flush=True,
        )


def setup(root, r):
    out = root / r
    if not out.parent.exists():
        prepare_fold((MEM / r).parent, out.parent)
    out.mkdir()
    return out


def reproduce(root, raw_dir):
    for r in RUNS:
        out = setup(root, r)
        params = parameters(r)
        export(out, params)
        evaluate(root, r, params, raw_dir, True)


def threshold_table(currents, weights, initial):
    cap = 176 * int(np.abs(weights).max(0).min())
    if not 1 <= initial <= cap:
        raise ValueError("invalid initial threshold")
    levels = np.unique(np.maximum(currents, 0))
    grid = np.unique(np.clip(np.outer(levels, np.arange(1, TICKS + 1)) + 1, 1, cap))
    subset = grid[np.linspace(0, len(grid) - 1, 32, dtype=int)]
    candidates = sorted(
        set(map(int, subset)) | {int(initial)}, key=lambda t: (abs(t - initial), t)
    )
    return [(t, spike_counts(currents, t, TICKS).sum(1)) for t in candidates]


def metrics(pred, y):
    matrix = np.bincount(y.astype(int) * 5 + pred, minlength=25).reshape(5, 5)
    f1 = 2 * matrix.diagonal() / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    fp = np.array([matrix[:k, k:].sum() for k in (3, 4)])
    return f1, fp


def tune(x, y, params):
    w, t, b, u, cuts, gains = params
    thresholds = u[LOW].reshape(2, 10)
    if not np.all(thresholds == thresholds[:, :1]):
        raise ValueError("expected shared thresholds per Low group")
    weights = b[:, LOW]
    current = x.astype(np.int32) @ weights
    tables = []
    for j in range(2):
        group = slice(j * 10, j * 10 + 10)
        tables.append(
            threshold_table(current[:, group], weights[:, group], int(thresholds[j, 0]))
        )
    v = votes(x, w, t)
    bits = margins(x, b, u) >= cuts
    base = scores(v, bits, gains).argmax(1)
    # The other three decisions and global votes never vary in this search.
    decisions = []
    for value in (False, True):
        bits[:, 2] = value
        decisions.append(scores(v, bits, gains).argmax(1))
    original, fp = metrics(base, y)
    other = [0, 3, 4]
    best = original.mean()
    chosen = thresholds[:, 0].tolist()
    best_pred = base
    accepted = 0
    for left, a in tables[0]:
        for right, c in tables[1]:
            pred = np.where(c - a >= cuts[2], decisions[1], decisions[0])
            f1, alarms = metrics(pred, y)
            if np.any(f1[other] < original[other]) or np.any(alarms > fp):
                continue
            accepted += 1
            if f1.mean() > best + 1e-12:
                best = float(f1.mean())
                chosen = [left, right]
                best_pred = pred
    new = u.copy()
    new[LOW] = np.repeat(chosen, 10)
    np.testing.assert_array_equal(
        scores(v, margins(x, b, new) >= cuts, gains).argmax(1), best_pred
    )
    return (w, t, b, new, cuts, gains), {
        "before": thresholds[:, 0].tolist(),
        "after": chosen,
        "grid": [[t for t, _ in table] for table in tables],
        "admissible": accepted,
        "base": summary(base, y),
        "selected": summary(best_pred, y),
        "changed": int((base != best_pred).sum()),
    }


def calibrate(root):
    for r in RUNS:
        out = setup(root, r)
        x, y = load_data((MEM / r).parent / "ordinal", "cal")
        params, log = tune(x, y, parameters(r))
        export(out, params)
        dump(out / "calibration.json", log)
        print(
            r,
            log["before"],
            log["after"],
            log["base"]["macro_f1"],
            log["selected"]["macro_f1"],
            log["changed"],
            flush=True,
        )


def verify_selected(root, raw_dir):
    for r in RUNS:
        with np.load(root / r / "parameters.npz") as p:
            params = tuple(p[k] for k in ("w", "t", "b", "u", "cuts", "gains"))
        for i, (before, after) in enumerate(zip(parameters(r), params)):
            if i == 3:
                keep = np.ones(len(before), bool)
                keep[LOW] = False
                before, after = before[keep], after[keep]
            np.testing.assert_array_equal(before, after)
        evaluate(root, r, params, raw_dir, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.output.mkdir(parents=True, exist_ok=False)
        reproduce(args.output / "baseline", args.raw)
        calibrate(args.output / "selected")
        verify_selected(args.output / "selected", args.raw)
    from compare_selective_low import compare

    compare(args.output)
