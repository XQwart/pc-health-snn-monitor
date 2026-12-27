"""Rescale the direct path of a frozen 16+16 checkpoint before joint quantization."""

import argparse
import json
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from encoder_skip import inputs
from evaluate_competitive256 import graph_spec, votes
from evaluate_encoder_skip import replay
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import calibrate
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import TICKS

MIX = Path("runs/encoder_mix16")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def quantize(weights, mask, alpha):
    if alpha not in ALPHAS:
        raise ValueError("unexpected scale")
    w = weights.copy()
    w[592:] *= alpha
    active = mask.copy()
    if alpha == 0:
        active[592:] = False
    q, _ = quantize_head_weights(w, head_mask=active)
    if np.count_nonzero(q[592:]) != np.count_nonzero(active[592:]):
        raise ValueError("direct channel mismatch")
    return q


def pick(scores):
    # Retain the original path on ties, otherwise prefer the smaller change.
    return max(range(len(scores)), key=lambda i: (scores[i], ALPHAS[i]))


FINE = tuple(i / 100 for i in range(70, 101, 5))


def stable_pick(block_scores):
    if np.shape(block_scores) != (len(FINE), 3) or not np.isfinite(block_scores).all():
        raise ValueError("expected three finite block scores for each scale")
    return max(
        range(len(FINE)),
        key=lambda i: (min(block_scores[i]), float(np.mean(block_scores[i])), FINE[i]),
    )


def fit(train, root, r, *, fixed_centers=False, stable=False):
    if stable and not fixed_centers:
        raise ValueError("stable selection requires fixed centers")
    alphas = FINE if stable else ALPHAS
    src = MIX / r
    out = root / r
    out.mkdir(parents=True)
    lines = np.load(src / "lines.npy")
    np.save(out / "lines.npy", lines)
    epoch = json.loads((src / "model.json").read_text())["selected_epoch"]
    with (
        np.load(src / "global/initial.npz") as init,
        np.load(src / f"global/epoch{epoch}.npz") as z,
    ):
        mask = init["head_mask"]
        weights = z["weights"]
    x, y, _ = inputs(train, r, "cal", lines)
    scores = []
    candidates = []
    audits = []
    if fixed_centers:
        from fixed_mix import project

        original = quantize(weights, mask, 1.0)
    blocks = np.array_split(np.arange(len(y)), 3)
    block_scores = []
    for alpha in alphas:
        w = (
            project(original, alpha)
            if fixed_centers
            else quantize(weights, mask, alpha)
        )
        t = calibrate(x, w, y, TICKS)
        graph = graph_spec(w, t)
        audit = ah.audit_altai_network(graph)
        if (
            not audit["within_4_unique_weights"]
            or not audit["within_8bit_weights"]
            or audit["bias_out_of_range_neurons"]
            or any(
                p["max_fanin_per_neuron"] > 512 for p in audit["populations"].values()
            )
        ):
            raise ValueError("invalid graph")
        for key in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
            audit.pop(key, None)
        audit.update(ticks_per_forecast=11, decision_delay_from_first_input=12)
        audits.append(audit)
        pred = votes(x, w, t).argmax(1)
        scores.append(summary(pred, y)["macro_f1"])
        if stable:
            block_scores.append([summary(pred[b], y[b])["macro_f1"] for b in blocks])
        candidates.append((w, t))
    with np.load(src / "parameters.npz") as old:
        np.testing.assert_array_equal(candidates[-1][0], old["weights"])
        np.testing.assert_array_equal(candidates[-1][1], old["thresholds"])
    info = {}
    if stable:
        with np.load(Path("runs/encoder_mix_fixed") / r / "grid.npz") as prev:
            for a in (0.75, 1.0):
                for part, k in enumerate(("weights", "thresholds")):
                    np.testing.assert_array_equal(
                        candidates[alphas.index(a)][part], prev[k][ALPHAS.index(a)]
                    )
        info = {
            "blocks": block_scores,
            "support": [np.bincount(y[b], minlength=5).tolist() for b in blocks],
            "pooled_alpha": alphas[
                max(range(len(scores)), key=lambda i: (scores[i], alphas[i]))
            ],
        }
    idx = stable_pick(block_scores) if stable else pick(scores)
    w, t = candidates[idx]
    ah.save_altai_spec(graph_spec(w, t), out / "global.npz")
    np.savez_compressed(
        out / "grid.npz",
        weights=np.stack([a for a, b in candidates]),
        thresholds=np.stack([b for a, b in candidates]),
        alphas=alphas,
    )
    dump(
        out / "model.json",
        {
            "epoch": epoch,
            "fixed_centers": fixed_centers,
            "cal_macro": scores,
            "alphas": alphas,
            **info,
            "selected_alpha": alphas[idx],
            "audit": audits[idx],
            "physical_altai_checked": False,
        },
    )
    print(r, alphas[idx], scores, flush=True)


def evaluate(raw_dir, root, r):
    out = root / r
    lines = np.load(out / "lines.npy")
    alpha = json.loads((out / "model.json").read_text())["selected_alpha"]
    with np.load(out / "grid.npz") as grid:
        weights, thresholds = grid["weights"], grid["thresholds"]
        index = grid["alphas"].tolist().index(alpha)
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        raw = load_split(raw_dir, "train" if split == "val" else "test")
        x, y, ts = inputs(raw, r, split, lines)
        name = f"{split}_predictions.npz"
        counts = np.stack([votes(x, w, t) for w, t in zip(weights, thresholds)])
        with np.load(MIX / r / name) as old:
            np.testing.assert_array_equal(old["timestamps"], ts)
            np.testing.assert_array_equal(old["y"], y)
            np.testing.assert_array_equal(old["votes"], counts[-1])
        start = np.searchsorted(raw.timestamps, ts[0])
        actual, pred = replay(out, raw.values[start : start + len(y)], raw.metrics)
        np.testing.assert_array_equal(actual, x)
        v = counts[index]
        np.testing.assert_array_equal(pred, v.argmax(1))
        np.savez_compressed(
            out / name,
            timestamps=ts,
            y=y,
            scaled=pred,
            votes=v,
            grid_predictions=counts.argmax(2),
        )
        print(r, split, alpha, summary(pred, y)["macro_f1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["all", "fit", "evaluate"], default="all")
    p.add_argument("--fixed-centers", action="store_true")
    p.add_argument("--stable", action="store_true")
    args = p.parse_args()
    if args.stage != "evaluate":
        train = load_split(args.raw, "train")
        for run in RUNS:
            fit(
                train,
                args.output,
                run,
                fixed_centers=args.fixed_centers or args.stable,
                stable=args.stable,
            )
    if args.stage != "fit":
        for run in RUNS:
            evaluate(args.raw, args.output, run)
