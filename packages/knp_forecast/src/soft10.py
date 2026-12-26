"""Global WTA plus signed evidence from four binary KNP specialists."""

from itertools import product

import altai_hardware as ah
import numpy as np
from evaluate_multitick import make_spec
from hybrid10 import PAIRS, TICKS
from tree10 import PATHS

# WTA, heating, strong, shared leaf gain. Sharing limits incoming magnitudes.
GRID = [
    (a, h, s, b, b)
    for a, h, s, b in product(
        (1, 2, 4), (1, 2, 4, 8, 16), (1, 2, 4, 8, 16), (1, 2, 4, 8, 16)
    )
]


def scores(votes, bits, gains):
    a, *g = gains
    return a * votes.astype(np.int32) + ((2 * bits.astype(np.int32) - 1) * g) @ PATHS.T


def select(votes, bits, y):
    values = []
    for gains in GRID:
        pred = scores(votes, bits, gains).argmax(1)
        cm = np.bincount(5 * y.astype(int) + pred, minlength=25).reshape(5, 5)
        values.append(
            float((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())
        )
    return GRID[int(np.argmax(values))], values


def soft_spec(w, t, cuts, gains, *, partitioned=False):
    a, *g = gains
    head = make_spec(w, t, TICKS, partitioned=partitioned)
    gates = ah.AltAIPopulationSpec("gates", 4, 1, 1 - np.asarray(cuts))
    # Score difference j-i includes one constant per signed specialist.
    delta = np.array([PATHS[j] - PATHS[i] for i, j in PAIRS]) * g
    compare = ah.AltAIPopulationSpec("compare", 10, 1, -delta.sum(1))
    winner = ah.AltAIPopulationSpec("winner", 5, 1, 1 - np.arange(5))
    projections = list(head.projections)
    wta = [
        (10 * c + r, k, weight)
        for k, (i, j) in enumerate(PAIRS)
        for c, weight in [(i, -a), (j, a)]
        for r in range(10)
    ]
    for delay in range(1, TICKS + 1):
        projections.append(
            ah.AltAIProjectionSpec(
                f"gate_{delay}",
                "head",
                "gates",
                50 + np.arange(80),
                np.arange(80) // 20,
                np.where(np.arange(80) % 20 < 10, -1, 1),
                delay=delay,
            )
        )
        # Wait one extra tick for the four specialist decisions.
        projections.append(
            ah.AltAIProjectionSpec(
                f"global_{delay}", "head", "compare", *np.array(wta).T, delay=delay + 1
            )
        )
    post, pre = np.nonzero(delta)
    projections.append(
        ah.AltAIProjectionSpec(
            "bonus", "gates", "compare", pre, post, 2 * delta[post, pre]
        )
    )
    edges = [(k, c, v) for k, (i, j) in enumerate(PAIRS) for c, v in [(i, -1), (j, 1)]]
    projections.append(
        ah.AltAIProjectionSpec("unbeaten", "compare", "winner", *np.array(edges).T)
    )
    return ah.AltAINetworkSpec(
        head.n_inputs,
        [*head.populations, gates, compare, winner],
        projections,
        "winner",
        output_delay_ticks=4,
    )
