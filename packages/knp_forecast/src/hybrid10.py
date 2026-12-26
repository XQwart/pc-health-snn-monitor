"""Hybrid KNP readout for a 336-line memory stream. All decisions are spiking."""

from itertools import combinations
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_multitick import make_spec, present, spike_counts
from native_classifier import DEFAULT_BACKEND, _class_metrics

TICKS = 10
PAIRS = list(combinations(range(5), 2))
# (WTA gain, per-bit match bonus). Both heads contribute in every candidate.
GAINS = [(8, 1), (4, 1), (2, 1), (1, 1), (1, 2), (1, 4), (1, 8), (1, 16)]


def class_support(bits):
    codes = np.arange(4) < np.arange(5)[:, None]
    return (bits[:, None, :] == codes[None, :, :]).sum(axis=2)


def fuse(votes, bits, gains):
    a, b = gains
    return (a * votes + b * class_support(bits)).argmax(axis=1)


def choose_gain(votes, bits, y):
    scores = [_class_metrics(fuse(votes, bits, pair), y)["macro_f1"] for pair in GAINS]
    return GAINS[int(np.argmax(scores))], scores


def hybrid_spec(wta, wta_thresholds, ordinal, ordinal_thresholds, gains):
    """A ten-step delay line aligns WTA counts with the first ordinal code.

    At the last active step, comparator (i,j), i<j, fires iff j beats i.
    All weights and delays are integer. The lower index wins equal scores.
    """
    a, b = gains
    head = make_spec(
        np.column_stack((wta, ordinal)),
        np.r_[wta_thresholds, ordinal_thresholds],
        TICKS,
    )
    # For class j vs i, the change in matching bits is sum(2*bit-1)
    # over thresholds i..j-1. Put the constant term in the neuron leak.
    compare = ah.AltAIPopulationSpec(
        "compare", 10, 1, np.array([-b * (j - i) for i, j in PAIRS])
    )
    winner = ah.AltAIPopulationSpec("winner", 5, 1, 1 - np.arange(5))
    projections = list(head.projections)
    for delay in range(1, TICKS + 1):
        edges = []
        for k, (i, j) in enumerate(PAIRS):
            for c, weight in ((i, -a), (j, a)):
                edges.extend((10 * c + r, k, weight) for r in range(10))
            if delay == TICKS:
                edges.extend((50 + r, k, 2 * b) for r in range(i, j))
        projections.append(
            ah.AltAIProjectionSpec(
                f"vote_{delay}", "head", "compare", *np.array(edges).T, delay=delay
            )
        )
    # Winner j must beat all lower indices and lose to no higher index.
    edges = [(k, c, w) for k, (i, j) in enumerate(PAIRS) for c, w in ((i, -1), (j, 1))]
    projections.append(
        ah.AltAIProjectionSpec("unbeaten", "compare", "winner", *np.array(edges).T)
    )
    return ah.AltAINetworkSpec(
        head.n_inputs,
        [*head.populations, compare, winner],
        projections,
        "winner",
        output_delay_ticks=3,
    )


def reference(memory, wta, wta_thresholds, ordinal, ordinal_thresholds):
    counts = spike_counts(memory.astype(np.int32) @ wta, wta_thresholds, TICKS)
    votes = counts.reshape(-1, 5, 10).sum(2)
    bits = memory.astype(np.int32) @ ordinal >= ordinal_thresholds
    return votes, bits


def infer(spec, memory, batch_size=512):
    """Return exactly one KNP decision per window. Each boundary resets charge."""
    predictions = []
    for start in range(0, len(memory), batch_size):
        data = present(memory[start : start + batch_size], spec.n_inputs, TICKS)
        raw = ah.run_knp_altai_network(spec, data, backend_path=str(DEFAULT_BACKEND))
        selected = raw.reshape(-1, TICKS + 1, 5)[:, TICKS - 1]
        if not np.all(selected.sum(1) == 1):
            raise RuntimeError("expected one winner per sample")
        predictions.append(selected.argmax(1))
    return np.concatenate(predictions)


def ordinal_weights(path):
    with np.load(Path(path) / "altai_spec.npz") as z:
        w = np.zeros((336, 4), dtype=np.int32)
        w[z["proj_1_pre"], z["proj_1_post"]] = z["proj_1_weight"]
        return w, z["pop_1_thr"]
