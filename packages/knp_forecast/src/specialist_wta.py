"""Route only a 2/3 original winner to A and only a 4 original winner to B."""

from itertools import product

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import make_spec
from evaluate_tree10 import select_node
from forecast_data import load_split
from hybrid10 import PAIRS, TICKS
from predict_hybrid10 import predict
from run_specialist_wta import BASE, EXPERTS, MEM, features, targets
from tree10 import margins

# Half-width of the abstention band around each binary decision.
WIDTHS = (None, 16, 8, 4, 2, 1, 0)


def thresholds(cuts, widths):
    a, b = cuts
    left, right = widths
    # Gate values are compared to dA, -dA and -dB respectively.
    return np.array(
        [
            101 if left is None else a + left,
            101 if left is None else 1 - a + left,
            101 if right is None else 1 - b + right,
        ],
        dtype=np.int32,
    )


def route(v, diff, gates):
    raw = v.argmax(1)
    pred = raw.copy()
    pred[(raw == 2) & (diff[:, 0] >= gates[0])] = 3
    pred[(raw == 3) & (-diff[:, 0] >= gates[1])] = 2
    veto = (raw == 4) & (-diff[:, 1] >= gates[2])
    pred[veto] = v[veto, :4].argmax(1)
    return pred


def tune(v, diff, cuts, y):
    base = v.argmax(1)
    best = None
    for widths in product(WIDTHS, repeat=2):
        gates = thresholds(cuts, widths)
        p = route(v, diff, gates)
        cm = np.bincount(y.astype(int) * 5 + p, minlength=25).reshape(5, 5)
        score = float((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())
        rank = (score, -int((base != p).sum()), widths.count(None))
        if best is None or rank > best:
            best = rank
            choice = (widths, gates, score)
    return choice


def decision_graph(gates):
    """Delayed Global comparisons, independent veto and tie-safe alternate WTA."""
    compare = ah.AltAIPopulationSpec("compare", 10, 1, 0)
    flags = ah.AltAIPopulationSpec("flags", 3, 1, 1 - np.asarray(gates))
    # Cells 0..4 select the original winner, 5..8 the winner without class 4.
    top = ah.AltAIPopulationSpec("top", 9, 1, 1 - np.r_[np.arange(5), np.arange(4)])
    # Paths 0..4 keep the winner, 5..6 switch 2/3, 7..10 replace a vetoed 4.
    paths = ah.AltAIPopulationSpec("paths", 11, np.repeat([1, 2, 3], [5, 2, 4]), 0)
    final = ah.AltAIPopulationSpec("winner", 5, 1, 0)
    edges = []

    def connect(name, src, dst, triples, delay=1):
        edges.append(
            ah.AltAIProjectionSpec(name, src, dst, *np.array(triples).T, delay=delay)
        )

    pairs = [
        (10 * c + n, k, z)
        for k, (i, j) in enumerate(PAIRS)
        for c, z in ((i, -1), (j, 1))
        for n in range(10)
    ]
    experts = [
        (start + n, k, sign * (-1 if n < 10 else 1))
        for k, (start, sign) in enumerate([(50, 1), (50, -1), (70, -1)])
        for n in range(20)
    ]
    for delay in range(1, TICKS + 1):
        connect(f"comparison_{delay}", "head", "compare", pairs, delay)
        connect(f"expert_{delay}", "head", "flags", experts, delay)
    winners = [
        (k, c + offset, z)
        for k, (i, j) in enumerate(PAIRS)
        for offset in ([0, 5] if j < 4 else [0])
        for c, z in [(i, -1), (j, 1)]
    ]
    connect("rank", "compare", "top", winners)
    connect(
        "routes",
        "top",
        "paths",
        [(i, i, 1) for i in range(5)]
        + [(2, 5, 1), (3, 6, 1)]
        + [(source, c + 7, 1) for c in range(4) for source in (4, c + 5)],
    )
    connect(
        "edits",
        "flags",
        "paths",
        [(0, 2, -1), (1, 3, -1), (2, 4, -1), (0, 5, 1), (1, 6, 1)]
        + [(2, c + 7, 1) for c in range(4)],
        2,
    )
    connect(
        "merge",
        "paths",
        "winner",
        [(i, c, 1) for i, c in enumerate([0, 1, 2, 3, 4, 3, 2, 0, 1, 2, 3])],
    )
    return [compare, flags, top, paths, final], edges


def graph_spec(w, t, gates):
    head = make_spec(w, t, TICKS, partitioned=True)
    pops, edges = decision_graph(gates)
    return ah.AltAINetworkSpec(
        head.n_inputs,
        [*head.populations, *pops],
        [*head.projections, *edges],
        "winner",
        output_delay_ticks=5,
    )


def frozen(r):
    ref = BASE / r
    epoch = read(ref / "model.json")["selected_epoch"]
    with np.load(ref / f"cal{epoch}.npz") as z:
        return z["weights"], z["thresholds"]


def calibrate(out, r):
    x, y = features(out, "cal")
    w, t = frozen(r)
    v = votes(x, w, t)
    parts = [
        select_node(out / name, x[keep], positive[keep])
        for name, (keep, positive) in zip(EXPERTS, targets(y))
    ]
    weights, thresholds_by_node, cuts, nodes = zip(*parts)
    b = np.column_stack(weights)
    u = np.concatenate(thresholds_by_node)
    diff = margins(x, b, u)
    widths, gates, score = tune(v, diff, cuts, y)
    graph = graph_spec(np.column_stack([w, b]), np.r_[t, u], gates)
    audit = ah.audit_altai_network(graph)
    if (
        not (audit["within_4_unique_weights"] and audit["within_8bit_weights"])
        or audit["bias_out_of_range_neurons"]
    ):
        raise ValueError("invalid graph")
    for k in ("latency_ms_at_2000hz", "estimated_power_mw_upper_bound"):
        audit.pop(k, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=14)
    ah.save_altai_spec(graph, out / "specialist.npz")
    np.savez_compressed(
        out / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts, gates=gates
    )
    dump(
        out / "model.json",
        {
            "source": str(BASE / r),
            "global_epoch": read(BASE / r / "model.json")["selected_epoch"],
            "experts": dict(zip(EXPERTS, nodes)),
            "cuts": cuts,
            "widths": widths,
            "gates": gates.tolist(),
            "baseline_cal": summary(v.argmax(1), y)["macro_f1"],
            "cal": score,
            "audit": audit,
            "physical_altai_checked": False,
        },
    )
    return w, t, b, u, gates


def evaluate(root, r, raw_dir):
    out = root / r
    w, t, b, u, gates = calibrate(out, r)
    verify(
        out,
        r,
        raw_dir,
        w,
        t,
        lambda x: margins(x, b, u),
        lambda v, d: route(v, d, gates),
    )


def verify(out, r, raw_dir, w, t, signed_votes, decide):
    """Check a specialist graph against Global votes and raw KNP inference."""
    src = MEM / out.parent.name / "ordinal"
    results = {}
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        x, y = features(out, split)
        v = votes(x, w, t)
        diff = signed_votes(x)
        expected = decide(v, diff)
        name = f"{split}_predictions.npz"
        raw = load_split(raw_dir, "train" if split == "val" else "test")
        start = read(src / "run.json")["split_rows"][split][0]
        rows = slice(start, start + len(y))
        ts = raw.timestamps[rows]
        with np.load(BASE / r / name) as old:
            np.testing.assert_array_equal(ts, old["timestamps"])
            np.testing.assert_array_equal(y, old["y"])
            np.testing.assert_array_equal(v, old["votes"])
        pred = predict(out, raw.values[rows], raw.metrics)
        np.testing.assert_array_equal(pred, expected)
        np.savez_compressed(
            out / name, timestamps=ts, y=y, pred=pred, votes=v, margins=diff
        )
        results[split] = summary(pred, y) | {
            "checked": len(y),
            "raw_windows": len(y),
            "mismatches": 0,
        }
        dump(out / "metrics.json", results)
        print(out, split, results[split]["macro_f1"], flush=True)
