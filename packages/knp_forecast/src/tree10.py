"""Four parallel binary populations with a spiking decision tree readout."""

import altai_hardware as ah
import numpy as np
from evaluate_multitick import make_spec, spike_counts
from train_hybrid10 import TICKS

# Required decisions for each leaf. Zero ignores the node, -1 requires silence.
PATHS = np.array(
    [[-1, 0, 0, 0], [1, -1, -1, 0], [1, -1, 1, 0], [1, 1, 0, -1], [1, 1, 0, 1]]
)


def decode(bits):
    heat, strong, low, high = np.asarray(bits, dtype=int).T
    return np.where(heat, np.where(strong, 3 + high, 1 + low), 0)


def margins(memory, weights, thresholds):
    counts = spike_counts(memory.astype(np.int32) @ weights, thresholds, TICKS)
    votes = counts.reshape(len(memory), -1, 2, 10).sum(3)
    return votes[:, :, 1] - votes[:, :, 0]


def tree_spec(weights, thresholds, cuts, *, partitioned=False):
    head = make_spec(weights, thresholds, TICKS, partitioned=partitioned)
    gates = ah.AltAIPopulationSpec("gates", 4, 1, 1 - np.asarray(cuts))
    leaves = ah.AltAIPopulationSpec("winner", 5, 1, 1 - (PATHS > 0).sum(1))
    projections = list(head.projections)
    for delay in range(1, TICKS + 1):
        projections.append(
            ah.AltAIProjectionSpec(
                f"vote_{delay}",
                "head",
                "gates",
                np.arange(80),
                np.arange(80) // 20,
                np.where(np.arange(80) % 20 < 10, -1, 1),
                delay=delay,
            )
        )
    post, pre = np.nonzero(PATHS)
    projections.append(
        ah.AltAIProjectionSpec("paths", "gates", "winner", pre, post, PATHS[post, pre])
    )
    return ah.AltAINetworkSpec(
        head.n_inputs,
        [*head.populations, gates, leaves],
        projections,
        "winner",
        output_delay_ticks=3,
    )


def binary_cut(diff, positive):
    # Search all attainable signed decision margins using cumulative counts.
    hist = np.bincount(diff + 100 + 201 * positive.astype(int), minlength=402).reshape(
        2, 201
    )
    tn, fn = np.pad(hist.cumsum(1), ((0, 0), (1, 0)))
    fp, tp = hist.sum(1)
    fp, tp = fp - tn, tp - fn
    score = tp / np.maximum(1, 2 * tp + fp + fn) + tn / np.maximum(1, 2 * tn + fp + fn)
    ties = np.flatnonzero(score == score.max()) - 100
    return float(score.max()), int(ties[np.argmin(abs(ties - 1))])


def calibrate_node(memory, w, positive, group_size=10):
    x = (memory.astype(np.int32) @ w).reshape(-1, 2, group_size)
    cap = 176 * np.abs(w).max(0).reshape(2, group_size).min(1)
    tables = []
    for j in range(2):
        vals = np.unique(np.maximum(0, x[:, j]))
        grid = np.unique(
            np.clip(np.outer(vals, np.arange(1, TICKS + 1)) + 1, 1, cap[j])
        )
        grid = grid[np.unique(np.linspace(0, len(grid) - 1, 16).astype(int))]
        tables.append([(t, spike_counts(x[:, j], t, TICKS).sum(1)) for t in grid])
    best = -1
    for left, a in tables[0]:
        for right, b in tables[1]:
            score, cut = binary_cut(b - a, positive)
            if score > best:
                best = score
                result = (
                    score,
                    np.repeat([left, right], group_size).astype(np.int32),
                    cut,
                )
    return result


def tune_paths(diff, y, cuts, decoder=decode):
    """Coordinate search on cal only. Retain conditional cuts on ties."""

    def score(pred):
        cm = np.bincount(y.astype(int) * 5 + pred, minlength=25).reshape(5, 5)
        return (2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()

    selected = np.array(cuts).copy()
    best = score(decoder(diff >= selected))
    for _ in range(4):
        start = best
        for j in range(4):
            trial = selected.copy()
            for c in np.unique(np.r_[-100, diff[:, j] + 1]):
                trial[j] = c
                value = score(decoder(diff >= trial))
                if value > best + 1e-12:
                    best = value
                    selected[j] = c
        if start == best:
            break
    return selected
