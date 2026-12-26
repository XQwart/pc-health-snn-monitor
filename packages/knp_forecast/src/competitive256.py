"""Sparse top-two teacher rewards and a global KNP classifier."""

import argparse
from pathlib import Path

import numpy as np
from expansion256 import hidden_teacher, initialize_hidden
from multitick_head import load_data
from native_classifier import sparse_head_mask
from train_hybrid10 import initialize_width, train_teacher


def top_two(memory, weights, eligible, seed, epoch):
    # Rank by unforced input at the start of the epoch. Randomize ties only.
    x = (memory.astype(np.float32) @ weights).reshape(-1, 16, 16)
    ties = np.random.default_rng([seed, epoch]).random(x.shape)
    order = np.lexsort((ties, -x), axis=2)
    chosen = np.zeros_like(x, dtype=bool)
    np.put_along_axis(chosen, order[:, :, :2], True, axis=2)
    return chosen.reshape(eligible.shape) & eligible


def global_init(seed):
    w, mask = initialize_width(seed, 50)
    extra = sparse_head_mask(256, 50, 32, seed + 12000)
    h = (
        np.random.default_rng(seed + 12000)
        .uniform(-0.05, 0.05, extra.shape)
        .astype(np.float32)
    )
    return np.vstack([w, h * extra]), np.vstack([mask, extra])


def train(source, out, seed, stage, *, quantize_between_epochs=False):
    m, y = load_data(source, "fit")
    if stage == "hidden":
        train_teacher(
            source,
            out / "hidden",
            seed + 9000,
            5,
            m,
            hidden_teacher(y),
            ticks=1,
            init=initialize_hidden(seed),
            reward_fn=top_two,
            quantize_between_epochs=quantize_between_epochs,
        )
    else:
        with np.load(out / "fit_hidden.npz") as z:
            x = np.column_stack([m, z["hidden"]])
        teacher = y[:, None] == np.arange(50) // 10
        train_teacher(
            source,
            out / "global",
            seed,
            5,
            x,
            teacher,
            init=global_init(seed),
            quantize_between_epochs=quantize_between_epochs,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stage", choices=["hidden", "global"], required=True)
    train(**vars(p.parse_args()))
