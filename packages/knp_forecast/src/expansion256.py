"""Layerwise KNP training on a frozen memory stream, with a direct skip."""

import argparse
from pathlib import Path

import numpy as np
from multitick_head import load_data
from native_classifier import sparse_head_mask
from train_hybrid10 import initialize_width, train_teacher
from train_tree10 import NODES, targets


def hidden_teacher(y):
    # Four splits, both polarities, 32 distinct receptive fields per group.
    bits = y[:, None] >= np.arange(1, 5)
    return np.repeat(np.stack([~bits, bits], axis=2), 32, axis=2).reshape(len(y), 256)


def initialize_hidden(seed):
    mask = sparse_head_mask(336, 256, 42, seed + 9000)
    w = (
        np.random.default_rng(seed + 9000)
        .uniform(-0.05, 0.05, mask.shape)
        .astype(np.float32)
    )
    return w * mask, mask


def train_hidden(source, out, seed):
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
    )


def initialize_head(seed, width=20):
    w, mask = initialize_width(seed, width)
    extra = sparse_head_mask(256, width, 32, seed + 12000)
    h = (
        np.random.default_rng(seed + 12000)
        .uniform(-0.05, 0.05, extra.shape)
        .astype(np.float32)
    )
    return np.vstack([w, h * extra]), np.vstack([mask, extra])


def train_tree(source, out, seed):
    m, y = load_data(source, "fit")
    with np.load(out / "fit_hidden.npz") as z:
        features = np.column_stack([m, z["hidden"]])
    for i, (name, (keep, positive)) in enumerate(zip(NODES, targets(y))):
        node_seed = seed + i * 1000
        teacher = positive[keep, None] == (np.arange(20) >= 10)
        train_teacher(
            source,
            out / name,
            node_seed,
            5,
            features[keep],
            teacher,
            init=initialize_head(node_seed),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stage", choices=["hidden", "tree"], required=True)
    args = p.parse_args()
    (train_hidden if args.stage == "hidden" else train_tree)(
        args.source, args.out, args.seed
    )
