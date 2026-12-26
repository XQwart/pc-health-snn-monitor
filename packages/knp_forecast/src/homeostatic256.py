"""Causal frequency correction for Top-2 teachers. KNP updates all synapses."""

import argparse
from pathlib import Path

import numpy as np
from expansion256 import hidden_teacher, initialize_hidden
from multitick_head import load_data
from train_hybrid10 import train_teacher

GAIN = 4.0
PRIOR = 32
TARGET = 2 / 16


def balanced_top_two(memory, weights, eligible, seed, epoch, gain=GAIN):
    """Reset counts each epoch. Only previous eligible windows affect the penalty."""
    x = (memory.astype(np.float32) @ weights).reshape(-1, 16, 16)
    ties = np.random.default_rng([seed, epoch]).random(x.shape)
    allowed = eligible.reshape(x.shape)
    if not np.all(allowed == allowed[:, :, :1]):
        raise ValueError("eligibility must be uniform within each group")
    chosen = np.zeros_like(x, dtype=bool)
    counts = np.full((16, 16), PRIOR * TARGET, dtype=float)
    seen = np.full((16, 1), PRIOR, dtype=float)
    for k, current in enumerate(x):
        # Express the correction in units of within-group input current spread.
        scale = current.std(axis=1, keepdims=True, dtype=np.float64)
        score = current - gain * scale * (counts / seen - TARGET)
        order = np.lexsort((ties[k], -score), axis=1)
        np.put_along_axis(chosen[k], order[:, :2], True, axis=1)
        chosen[k] &= allowed[k]
        counts += chosen[k]
        seen += allowed[k, :, :1]
    return chosen.reshape(eligible.shape)


def train_hidden(source, out, seed, *, quantize_between_epochs=False):
    m, y = load_data(source, "fit")
    train_teacher(
        source,
        out / "hidden",
        seed + 9000,
        5,
        m,
        hidden_teacher(y),
        ticks=1,
        init=initialize_hidden(seed),
        reward_fn=balanced_top_two,
        quantize_between_epochs=quantize_between_epochs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    train_hidden(**vars(p.parse_args()))
