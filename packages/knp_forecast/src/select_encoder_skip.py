"""Fit-only one-vs-rest mutual information for sparse Global WTA connections."""

import argparse
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from encoder_skip import BASE, FANIN, MEM, encoder, initialize, inputs
from evaluate_hybrid10 import dump
from forecast_data import load_split
from train_hybrid10 import train_teacher

RANDOM = Path("runs/encoder_skip32")
POOL = 96
MIN_SUPPORT = 10


def information(spikes, y):
    """Empirical mutual information in bits for each binary channel and class."""
    if (
        len(spikes) != len(y)
        or not np.isin(spikes, [0, 1]).all()
        or not np.array_equal(np.unique(y), np.arange(5))
    ):
        raise ValueError("expected binary spikes aligned with all five classes")
    n = len(y)
    active = spikes.sum(0, dtype=np.int64)
    scores = []
    for c in range(5):
        positive = y == c
        tp = spikes[positive].sum(0, dtype=np.int64)
        fp = active - tp
        table = (
            np.array(
                [[tp, fp], [positive.sum() - tp, n - positive.sum() - fp]], dtype=float
            )
            / n
        )
        expected = table.sum(0, keepdims=True) * table.sum(1, keepdims=True)
        ratio = np.divide(table, expected, out=np.ones_like(table), where=table > 0)
        scores.append((table * np.log2(ratio)).sum((0, 1)))
    return np.array(scores), active


def select(spikes, y, seed):
    scores, active = information(spikes, y)
    eligible = np.flatnonzero(np.minimum(active, len(y) - active) >= MIN_SUPPORT)
    if len(eligible) < POOL:
        raise ValueError("too few supported input channels")
    pools = eligible[np.argsort(-scores[:, eligible], axis=1, kind="stable")[:, :POOL]]
    rng = np.random.default_rng([seed, 24000, 96])
    direct = np.zeros((len(active), 50), bool)
    for j in range(50):
        direct[rng.choice(pools[j // 10], FANIN, replace=False), j] = True
    lines = np.flatnonzero(direct.any(1))
    _, (original, mask) = initialize(seed, len(active))
    new = direct[lines]
    extra = np.zeros(new.shape, np.float32)
    # Pair the exact initial weight sequence of each cell with its new input IDs.
    extra.T[new.T] = original[592:].T[mask[592:].T]
    return (
        lines,
        (np.vstack([original[:592], extra]), np.vstack([mask[:592], new])),
        scores,
        active,
        pools,
    )


def train(raw_dir, root, r):
    fold, name = r.split("/")
    seed = int(name[4:])
    enc = encoder(fold)
    x, y, ts = inputs(load_split(raw_dir, "train"), r, "fit", slice(None))
    lines, (weights, mask), scores, active, pools = select(x[:, 592:], y, seed)
    with (
        np.load(RANDOM / r / "global/initial.npz") as old,
        np.load(BASE / r / "global/initial.npz") as base,
    ):
        np.testing.assert_array_equal(weights[:592], base["weights"])
        np.testing.assert_array_equal(mask[:592], base["head_mask"])
        np.testing.assert_array_equal(
            weights.T[mask.T], old["weights"].T[old["head_mask"].T]
        )
    out = root / r
    out.mkdir(parents=True)
    np.save(out / "lines.npy", lines)
    np.savez_compressed(
        out / "selection.npz", scores=scores, active=active, pools=pools
    )
    labels = enc.labels()
    dump(
        out / "selection.json",
        {
            "windows": len(y),
            "first": int(ts[0]),
            "last": int(ts[-1]),
            "support": np.bincount(y).tolist(),
            "pool": POOL,
            "min_support": MIN_SUPPORT,
            "distinct_channels": len(lines),
            "channels": [
                {
                    "id": int(i),
                    "label": labels[i],
                    "connections": mask[592 + j].reshape(5, 10).sum(1).tolist(),
                }
                for j, i in enumerate(lines)
            ],
        },
    )
    features = np.column_stack([x[:, :592], x[:, 592 + lines]])
    print(r, features.shape, flush=True)
    train_teacher(
        MEM / fold / "ordinal",
        out / "global",
        seed,
        5,
        features,
        y[:, None] == np.arange(50) // 10,
        init=(weights, mask),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    args = p.parse_args()
    train(args.raw, args.output, args.run)
