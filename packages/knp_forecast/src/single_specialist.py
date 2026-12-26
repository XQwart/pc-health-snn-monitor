"""One boundary specialist, calibrated on three chronological slices of cal."""

from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_competitive256 import graph_spec as global_graph
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump
from evaluate_multitick import spike_counts
from hybrid10 import TICKS, infer
from run_single_specialist import GROUP
from run_soft_joint import quantized
from run_specialist_wta import BASE, features
from specialist_wta import WIDTHS, frozen, verify

BLOCKS = 3
CONTROL = Path("runs/specialist_wta_full")


def margin(x, weights, thresholds):
    counts = spike_counts(x.astype(np.int32) @ weights, thresholds, TICKS)
    neg, pos = np.hsplit(counts, 2)
    return pos.sum(1) - neg.sum(1)


def route(v, diff, gates):
    base = v.argmax(1)
    pred = base.copy()
    pred[(base == 2) & (diff >= gates[0])] = 3
    pred[(base == 3) & (-diff >= gates[1])] = 2
    return pred


def binary_cut(d, positive, block, limit):
    """Mean binary Macro-F1 at each integer cut, with the original tie rule."""
    size = 2 * limit + 1
    idx = (block * 2 + positive) * size + d + limit
    hist = np.bincount(idx, minlength=BLOCKS * 2 * size).reshape(BLOCKS, 2, size)
    tn, fn = np.pad(hist.cumsum(-1), ((0, 0), (0, 0), (1, 0))).transpose(1, 0, 2)
    fp = tn[:, -1:] - tn
    tp = fn[:, -1:] - fn
    scores = tp / np.maximum(1, 2 * tp + fp + fn) + tn / np.maximum(1, 2 * tn + fp + fn)
    avg = scores.mean(0)
    ties = np.flatnonzero(avg == avg.max())
    i = ties[np.argmin(np.abs(ties - limit - 1))]
    return float(avg[i]), int(i - limit), scores[:, i].tolist()


def calibrate_epoch(x, y, block, weights):
    group = weights.shape[1] // 2
    current = (x.astype(np.int32) @ weights).reshape(-1, 2, group)
    cap = 176 * np.abs(weights).max(0).reshape(2, group).min(1)
    tables = []
    for j in range(2):
        values = np.unique(np.maximum(0, current[:, j]))
        grid = np.unique(
            np.clip(np.outer(values, np.arange(1, TICKS + 1)) + 1, 1, cap[j])
        )
        grid = grid[np.unique(np.linspace(0, len(grid) - 1, 16).astype(int))]
        tables.append(
            [(int(t), spike_counts(current[:, j], t, TICKS).sum(1)) for t in grid]
        )
    best = None
    for left, a in tables[0]:
        for right, b in tables[1]:
            score, cut, scores = binary_cut(b - a, y == 3, block, group * TICKS)
            if best is None or score > best["mean"]:
                best = {
                    "mean": score,
                    "binary_blocks": scores,
                    "cut": cut,
                    "thresholds": [left, right],
                }
    return best


def macro(y, p):
    cm = np.bincount(y.astype(int) * 5 + p, minlength=25).reshape(5, 5)
    return float((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())


def tune(v, diff, cut, y, blocks, group):
    base = v.argmax(1)
    baseline = macro(y, base)
    rows = []
    best = None
    limit = TICKS * group
    for original in WIDTHS:
        width = None if original is None else round(original * group / 10)
        gates = [limit + 1] * 2 if width is None else [cut + width, 1 - cut + width]
        p = route(v, diff, gates)
        scores = [macro(y[i], p[i]) for i in blocks]
        changed = int((p != base).sum())
        row = {
            "width": width,
            "gates": gates,
            "blocks": scores,
            "mean": float(np.mean(scores)),
            "pooled": macro(y, p),
            "changed": changed,
        }
        rows.append(row)
        rank = (row["mean"], -changed, width is None)
        if row["pooled"] >= baseline and (best is None or rank > best):
            best, chosen = rank, row
    return chosen, rows


def select(folder, x, y, v):
    blocks = np.array_split(np.arange(len(y)), BLOCKS)
    ids = np.repeat(np.arange(BLOCKS), [len(i) for i in blocks])
    keep = np.isin(y, [2, 3])
    support = [np.bincount(y[i], minlength=5)[2:4].tolist() for i in blocks]
    if np.min(support) == 0:
        raise ValueError("Both classes are required in each calibration block")
    epochs = []
    for epoch in range(1, 6):
        w = quantized(folder, epoch)
        epochs.append(calibrate_epoch(x[keep], y[keep], ids[keep], w))
    epoch = int(np.argmax([e["mean"] for e in epochs])) + 1
    node = epochs[epoch - 1]
    b = quantized(folder, epoch)
    group = b.shape[1] // 2
    u = np.repeat(node["thresholds"], group).astype(np.int32)
    choice, widths = tune(v, margin(x, b, u), node["cut"], y, blocks, group)
    return (
        b,
        u,
        {
            "epoch": epoch,
            "group": group,
            "support": support,
            "epochs": epochs,
            "widths": widths,
            "selected": choice,
        },
    )


def graph_spec(w, t, gates, group=GROUP):
    """Merge Global with one boundary specialist (64 or 20 neurons)."""
    if group not in (10, GROUP) or w.shape[1] != 50 + 2 * group or TICKS != 10:
        raise ValueError(
            "expected Global and one 20/64-neuron specialist over 10 ticks"
        )
    graph = global_graph(w, t)
    early = ah.AltAIPopulationSpec("early", 2 * group, 1, 0)
    flags = ah.AltAIPopulationSpec("flags", 2, 1, 1 - np.asarray(gates))
    paths = ah.AltAIPopulationSpec("paths", 7, [1] * 5 + [2, 2], 0)
    final = ah.AltAIPopulationSpec("final", 5, 1, 0)
    graph.populations.extend([early, flags, paths, final])

    def connect(name, src, dst, edges, delay=1):
        graph.projections.append(
            ah.AltAIProjectionSpec(name, src, dst, *np.array(edges).T, delay=delay)
        )

    # With a constant current and hard reset the first five ticks have
    # 0, 1, 2 or 5 spikes: any(1..5) + spike(2) + 3*spike(1).
    # Eight inputs per neuron instead of ten keep each flag at fan-in <= 512.
    for delay in range(6, 11):
        connect(
            f"early_{delay}",
            "head",
            "early",
            [(50 + j, j, 1) for j in range(2 * group)],
            delay,
        )
    signs = [
        (j, k, direction * (1 if j >= group else -1))
        for k, direction in enumerate([1, -1])
        for j in range(2 * group)
    ]
    connect("any_early", "early", "flags", signs)
    for tick in (1, 2, 6, 7, 8, 9, 10):
        scale = 3 if tick == 1 else 1
        connect(
            f"count_{tick}",
            "head",
            "flags",
            [(50 + j, k, s * scale) for j, k, s in signs],
            12 - tick,
        )
    connect(
        "routes",
        "winner",
        "paths",
        [(i, i, 1) for i in range(5)] + [(2, 5, 1), (3, 6, 1)],
    )
    connect("edits", "flags", "paths", [(0, 2, -1), (1, 3, -1), (0, 5, 1), (1, 6, 1)])
    connect(
        "merge",
        "paths",
        "final",
        [(j, c, 1) for j, c in enumerate([0, 1, 2, 3, 4, 3, 2])],
    )
    graph.output_pop = "final"
    graph.output_delay_ticks = 5
    return graph


def audit_graph(graph):
    audit = ah.audit_altai_network(graph)
    if (
        not (audit["within_4_unique_weights"] and audit["within_8bit_weights"])
        or audit["bias_out_of_range_neurons"]
        or any(p["max_fanin_per_neuron"] > 512 for p in audit["populations"].values())
    ):
        raise ValueError("invalid graph")
    for key in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=14)
    return audit


def calibrate(out, r):
    x, y = features(out, "cal")
    w, t = frozen(r)
    b, u, choice = select(out / "boundary", x, y, votes(x, w, t))
    gates = choice["selected"]["gates"]
    graph = graph_spec(np.column_stack([w, b]), np.r_[t, u], gates)
    audit = audit_graph(graph)
    ah.save_altai_spec(graph, out / "specialist.npz")
    np.savez_compressed(out / "parameters.npz", w=w, t=t, b=b, u=u, gates=gates)
    dump(
        out / "model.json",
        {
            "source": str(BASE / r),
            "calibration": choice,
            "audit": audit,
            "physical_altai_checked": False,
        },
    )
    return w, t, b, u, gates


def verify_control(out, r):
    """Replay the 20-neuron control only where Global permits a switch."""
    x, y = features(out, "cal")
    w, t = frozen(r)
    b, u, choice = select(CONTROL / r / "boundary", x, y, votes(x, w, t))
    gates = choice["selected"]["gates"]
    graph = graph_spec(np.column_stack([w, b]), np.r_[t, u], gates, group=10)
    audit_graph(graph)
    folder = out / "control20"
    folder.mkdir(exist_ok=True)
    ah.save_altai_spec(graph, folder / "specialist.npz")
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        x, _ = features(out, split)
        v = votes(x, w, t)
        eligible = np.flatnonzero(np.isin(v.argmax(1), [2, 3]))
        pred = infer(graph, x[eligible])
        expected = route(v[eligible], margin(x[eligible], b, u), gates)
        np.testing.assert_array_equal(pred, expected)
        np.savez_compressed(folder / f"{split}.npz", indices=eligible, pred=pred)
        print(r, split, "A20 checked", len(pred), flush=True)


def evaluate(root, r, raw_dir):
    out = root / r
    w, t, b, u, gates = calibrate(out, r)
    verify(
        out,
        r,
        raw_dir,
        w,
        t,
        lambda x: margin(x, b, u),
        lambda v, d: route(v, d, gates),
    )
    verify_control(out, r)
