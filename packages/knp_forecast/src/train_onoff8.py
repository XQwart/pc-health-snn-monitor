"""Native Resource STDP for four ordinal thresholds, eight OFF and eight ON each."""

import argparse
from pathlib import Path

import numpy as np
from multitick_head import load_data
from train_hybrid10 import train_teacher


def teacher_bits(y):
    if y.ndim != 1 or np.any((y < 0) | (y > 4)):
        raise ValueError("expected classes 0..4")
    on = y[:, None] >= np.arange(1, 5)
    return np.repeat(np.stack([~on, on], axis=2), 8, axis=2).reshape(len(y), 64)


def train(source, out, seed):
    memory, y = load_data(source, "fit")
    train_teacher(source, out, seed, 5, memory, teacher_bits(y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    train(args.source, args.out, args.seed)
