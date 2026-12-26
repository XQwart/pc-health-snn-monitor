"""Ordinal OFF/ON vote margins and highest-active-bit spiking decoder."""

import altai_hardware as ah
import numpy as np
from evaluate_multitick import make_spec, spike_counts
from native_classifier import decode_ordinal
from train_hybrid10 import TICKS
from tree10 import binary_cut, calibrate_node, tune_paths


def votes(memory, w, t):
    spikes = spike_counts(memory.astype(np.int32) @ w, t, TICKS)
    return spikes.reshape(len(memory), 4, 2, 8).sum(3)


def difference(counts):
    return counts[:, :, 1].astype(np.int32) - counts[:, :, 0].astype(np.int32)


def calibrate(memory, w, y):
    params = [
        calibrate_node(memory, w[:, 16 * j : 16 * j + 16], y > j, group_size=8)
        for j in range(4)
    ]
    t = np.concatenate([x[1] for x in params])
    initial = np.array([x[2] for x in params])
    counts = votes(memory, w, t)
    diff = difference(counts)
    cuts = tune_paths(diff, y, initial, decoder=decode_ordinal)
    # Diagnostic only: drop OFF votes, keep identical ON synapses and neuron thresholds.
    on = counts[:, :, 1]
    on_initial = [binary_cut(on[:, j], y > j)[1] for j in range(4)]
    on_cuts = tune_paths(on, y, on_initial, decoder=decode_ordinal)
    return t, initial, cuts, on_cuts, counts


def spec(w, t, cuts):
    readout = make_spec(w, t, TICKS)
    gates = ah.AltAIPopulationSpec("gates", 4, 1, 1 - np.asarray(cuts))
    winner = ah.AltAIPopulationSpec("winner", 5, 1, [1, 0, 0, 0, 0])
    projections = list(readout.projections)
    ids = np.arange(64)
    for delay in range(1, TICKS + 1):
        projections.append(
            ah.AltAIProjectionSpec(
                f"margin_{delay}",
                "head",
                "gates",
                ids,
                ids // 16,
                np.where(ids % 16 < 8, -1, 1),
                delay=delay,
            )
        )
    # A bit excites its class and inhibits every lower class, including 0.
    edges = [(i, j, 1 if j == i + 1 else -1) for i in range(4) for j in range(i + 2)]
    projections.append(
        ah.AltAIProjectionSpec("highest", "gates", "winner", *np.array(edges).T)
    )
    return ah.AltAINetworkSpec(
        readout.n_inputs,
        [*readout.populations, gates, winner],
        projections,
        "winner",
        output_delay_ticks=3,
    )


def activity(counts, cuts):
    diff = difference(counts)
    bits = diff >= cuts
    return {
        "silent_all": int((counts.sum((1, 2)) == 0).sum()),
        "silent_pairs": (counts.sum(2) == 0).sum(0).tolist(),
        "silent_off": (counts[:, :, 0] == 0).sum(0).tolist(),
        "silent_on": (counts[:, :, 1] == 0).sum(0).tolist(),
        "mean_off_on": counts.mean(0).tolist(),
        "ties": (diff == 0).sum(0).tolist(),
        "invalid_codes": int((bits[:, 1:] & ~bits[:, :-1]).any(1).sum()),
    }
