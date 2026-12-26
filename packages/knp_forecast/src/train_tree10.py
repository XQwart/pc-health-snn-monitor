"""Train each conditional population with an independent KNP Resource STDP run."""

import argparse
from pathlib import Path

from multitick_head import load_data
from train_hybrid10 import train_population

NODES = ("heating", "strong", "low", "high")


def targets(y):
    return (
        (y >= 0, y >= 1),
        (y >= 1, y >= 3),
        ((y == 1) | (y == 2), y == 2),
        (y >= 3, y == 4),
    )


def train(source, out, seed, epochs=5):
    memory, y = load_data(source, "fit")
    for i, (name, (keep, positive)) in enumerate(zip(NODES, targets(y))):
        train_population(
            source,
            out / name,
            seed + i * 1000,
            epochs,
            memory[keep],
            positive[keep].astype(int),
            2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    train(args.source, args.out, args.seed)
