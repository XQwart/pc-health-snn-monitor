"""Select WTA epoch and fusion on cal. Verify exported hybrid in KNP CPU."""

import argparse
import json
import os
import sys
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_multitick import calibrate
from export_native_altai import quantize_head_weights
from hybrid10 import (
    GAINS,
    TICKS,
    choose_gain,
    fuse,
    hybrid_spec,
    infer,
    ordinal_weights,
    reference,
)
from multitick_head import load_data
from native_classifier import _class_metrics, decode_ordinal, runtime_env


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def summary(pred, y):
    report = _class_metrics(pred, y)
    for k in (3, 4):
        report[str(k)] = {
            "tp": int(((pred >= k) & (y >= k)).sum()),
            "fp": int(((pred >= k) & (y < k)).sum()),
            "fn": int(((pred < k) & (y >= k)).sum()),
        }
    return report


def branches(votes, bits):
    ordinal = decode_ordinal(bits)
    wta = votes.argmax(1)
    return {
        "ordinal": ordinal,
        "wta": wta,
        "fallback": np.where(votes.sum(1) > 0, wta, ordinal),
    }


def candidate(out, source, epoch):
    mem, y = load_data(source, "cal")
    with np.load(out / "initial.npz") as z:
        mask = z["head_mask"]
    with np.load(out / f"epoch{epoch}.npz") as z:
        w, _ = quantize_head_weights(z["weights"], head_mask=mask)
    th = calibrate(mem, w, y, TICKS)
    votes, bits = reference(mem, w, th, *ordinal_weights(source))
    score = _class_metrics(votes.argmax(1), y)["macro_f1"]
    pair, scores = choose_gain(votes, bits, y)
    np.savez_compressed(out / f"cal{epoch}.npz", weights=w, thresholds=th)
    dump(
        out / f"cal{epoch}.json",
        {
            "epoch": epoch,
            "wta_macro": score,
            "gains": pair,
            "fusion_scores": scores,
            "gains_grid": GAINS,
        },
    )
    print(out.name, epoch, score, pair, max(scores), flush=True)


def setup(out, source):
    log = json.loads((out / "training.json").read_text())
    rows = [
        json.loads((out / f"cal{r['epoch']}.json").read_text()) for r in log["epochs"]
    ]
    best = max(rows, key=lambda r: r["wta_macro"])
    with np.load(out / f"cal{best['epoch']}.npz") as z:
        params = (z["weights"], z["thresholds"], *ordinal_weights(source))
    spec = hybrid_spec(*params, best["gains"])
    audit = ah.audit_altai_network(spec)
    if not audit["within_4_unique_weights"] or not audit["within_8bit_weights"]:
        raise RuntimeError("invalid quantized hybrid")
    # The generic audit assumes one simulator input per forecast. Here that
    # input is a tick. Avoid reporting its latency as an end-to-end estimate.
    audit.pop("latency_ms_at_2000hz")
    audit.pop("estimated_power_mw_upper_bound")
    audit["ticks_per_forecast"] = TICKS + 1
    audit["decision_delay_from_first_input"] = TICKS - 1 + spec.output_delay_ticks
    ah.save_altai_spec(spec, out / "hybrid.npz")
    dump(
        out / "model.json",
        {
            "selection": best,
            "audit": audit,
            "active_ticks": TICKS,
            "reset_ticks": 1,
            "decision_index": TICKS - 1,
            "input": "frozen 336-neuron KNP memory",
            "memory_graph": "../memory.npz",
            "physical_altai_checked": False,
        },
    )
    return params, best["gains"], ah.load_altai_spec(out / "hybrid.npz")


def temporal_stop(source):
    run = json.loads((source / "run.json").read_text())
    start, stop = run["split_rows"]["val"]
    # Non-overlapping forward windows ending at 70%, 80%, 100% of train.
    next_boundary = {40: 0.7, 50: 0.8, 60: 1.0}[int(source.parent.name[1:])]
    return round(stop * next_boundary) - start - 1


def evaluate(out, source):
    params, gains, spec = setup(out, source)
    report = {}
    for split in (
        ["cal", "val", "test"] if source.parent.name == "f60" else ["cal", "val"]
    ):
        memory, y = load_data(source, split)
        if split == "val":
            n = temporal_stop(source)
            memory, y = memory[:n], y[:n]
        votes, bits = reference(memory, *params)
        pred = branches(votes, bits)
        expected = fuse(votes, bits, gains)
        pred["hybrid"] = infer(spec, memory)
        np.testing.assert_array_equal(pred["hybrid"], expected)
        with np.load(source / f"{split}_events.npz") as events:
            times = events["timestamps"][: len(y)]
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            y=y,
            timestamps=times,
            votes=votes,
            bits=bits,
            **pred,
        )
        report[split] = {key: summary(v, y) for key, v in pred.items()}
        report[split].update(
            silent=float((votes.sum(1) == 0).mean()),
            mismatches=0,
            window_count=len(y),
            start_ms=int(times[0]),
            last_ms=int(times[-1]),
        )
        print(
            split, {k: round(report[split][k]["macro_f1"], 4) for k in pred}, flush=True
        )
    dump(out / "metrics.json", report)


def memory_check(fold):
    """Verify first clock independently, before replay in the hybrid head."""
    from native_classifier import DEFAULT_BACKEND

    source = fold / "ordinal"
    full = ah.load_altai_spec(source / "altai_spec.npz")
    mem = ah.AltAINetworkSpec(
        full.n_inputs, [full.population("memory")], [full.projections[0]], "memory", 1
    )
    ah.save_altai_spec(mem, fold / "memory.npz")
    info = {}
    for split in ("fit", "cal", "val", "test"):
        with np.load(source / f"{split}_events.npz") as z:
            x = z["input_spikes"]
        actual = ah.run_knp_altai_network(mem, x, backend_path=str(DEFAULT_BACKEND))
        np.testing.assert_array_equal(actual, load_data(source, split)[0])
        info[split] = len(actual)
    dump(fold / "memory_check.json", {"checked": info, "mismatches": 0})


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_HYBRID_ENV"):
        env["KNP_HYBRID_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epoch", type=int)
    p.add_argument("--memory", action="store_true")
    args = p.parse_args()
    out = args.fold / f"seed{args.seed}"
    source = args.fold / "ordinal"
    if args.memory:
        memory_check(args.fold)
    elif args.epoch:
        candidate(out, source, args.epoch)
    else:
        evaluate(out, source)
