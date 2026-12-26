"""Alternate the replay stream each epoch, keeping the KNP teacher fixed."""

from pathlib import Path

import numpy as np
from dual_memory import BASE, SLOW
from multitick_head import load_data
from train_hybrid10 import train_population
from train_tree10 import NODES, targets

DUAL = Path("runs/dual_memory_full")


def streams(fold, split):
    x, y = load_data(BASE / fold / "ordinal", split)
    d, labels = load_data(DUAL / fold / "ordinal", split)
    if split == "val":
        x, y = x[: len(d)], y[: len(d)]
    np.testing.assert_array_equal(y, labels)
    np.testing.assert_array_equal(x[:, ~SLOW], d[:, ~SLOW])
    return x, d, y


def fit(out):
    fold = out.parent.name
    src = BASE / fold / "ordinal"
    seed = int(out.name[-1])
    x, d, y = streams(fold, "fit")
    train_population(src, out / "global", seed, 5, x, y, 5, alternate_memory=d)
    for i, (name, (keep, positive)) in enumerate(zip(NODES, targets(y))):
        train_population(
            src,
            out / name,
            seed + 1000 * i,
            5,
            x[keep],
            positive[keep].astype(int),
            2,
            alternate_memory=d[keep],
        )
