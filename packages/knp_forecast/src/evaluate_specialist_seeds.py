"""Calibrate each specialist independently. Replay every eligible case in KNP."""

from dataclasses import dataclass
from functools import lru_cache

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from compare_tree10 import RUNS
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from hybrid10 import infer
from run_specialist_seeds import SEEDS, WIDTHS, location
from run_specialist_wta import BASE, features
from single_specialist import audit_graph, graph_spec, margin, route, select
from specialist_wta import frozen


@dataclass
class Segment:
    timestamps: np.ndarray
    labels: np.ndarray
    votes: np.ndarray
    indices: np.ndarray
    inputs: np.ndarray

    @property
    def baseline(self):
        return self.votes.argmax(1)

    def restore(self, decisions):
        p = self.baseline
        if (
            decisions.shape != self.indices.shape
            or not np.isin(decisions, [2, 3]).all()
        ):
            raise ValueError("unexpected specialist decisions")
        p[self.indices] = decisions
        return p


def splits(r):
    return ("val", "test") if r.startswith("f60/") else ("val",)


@lru_cache(maxsize=8)
def segment(r, split):
    x, y = features(BASE / r, split)
    v = votes(x, *frozen(r))
    with np.load(BASE / r / f"{split}_predictions.npz") as z:
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(v, z["votes"])
        np.testing.assert_array_equal(v.argmax(1), z["global_wta"])
        ts = z["timestamps"]
    prior = read(BASE / r / "metrics.json")[split]
    if prior["raw_windows"] != len(y) or prior["mismatches"]:
        raise ValueError("unverified Global baseline")
    idx = np.flatnonzero(np.isin(v.argmax(1), [2, 3]))
    return Segment(ts, y, v, idx, x[idx])


@lru_cache(maxsize=5)
def calibration_data(r):
    x, y = features(BASE / r, "cal")
    w, t = frozen(r)
    return x, y, votes(x, w, t), w, t


def calibrate(root, seed, r, width):
    folder = location(root, seed, r, width)
    x, y, v, w, t = calibration_data(r)
    b, u, choice = select(folder, x, y, v)
    gates = choice["selected"]["gates"]
    graph = graph_spec(np.column_stack([w, b]), np.r_[t, u], gates, group=width // 2)
    model = {
        "source": str(BASE / r),
        "seed": seed,
        "neurons": width,
        "calibration": choice,
        "audit": audit_graph(graph),
    }
    return graph, model, b, u


def evaluate_one(root, seed, r, width):
    folder = location(root, seed, r, width)
    graph, model, b, u = calibrate(root, seed, r, width)
    ah.save_altai_spec(graph, folder / "specialist.npz")
    dump(folder / "model.json", model)
    print("calibrated", seed, r, width, flush=True)
    data = {s: segment(r, s) for s in splits(r)}
    # Each head presentation resets after ten ticks. Hidden and memory were
    # already run on the original continuous segments before selecting rows.
    x = np.vstack([a.inputs for a in data.values()])
    p = infer(ah.load_altai_spec(folder / "specialist.npz"), x)
    start = 0
    checks = {}
    metrics = {}
    for s, a in data.items():
        end = start + len(a.indices)
        diff = margin(a.inputs, b, u)
        expected = route(
            a.votes[a.indices], diff, model["calibration"]["selected"]["gates"]
        )
        np.testing.assert_array_equal(p[start:end], expected)
        checks[s + "_indices"] = a.indices
        checks[s + "_timestamps"] = a.timestamps[a.indices]
        checks[s + "_pred"] = p[start:end]
        checks[s + "_margin"] = diff
        metrics[s] = summary(a.restore(p[start:end]), a.labels) | {
            "knp_checked": len(expected),
            "mismatches": 0,
        }
        start = end
    np.savez_compressed(folder / "decisions.npz", **checks)
    dump(folder / "metrics.json", metrics)
    print("checked", seed, r, width, len(p), flush=True)


def evaluate(root):
    for seed in SEEDS:
        for r in RUNS:
            for width in WIDTHS:
                evaluate_one(root, seed, r, width)
