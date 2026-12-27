"""Constrain the native Resource STDP weight interval for encoder relays."""

import argparse
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from encoder_skip import MEM, inputs
from fixed_mix import DIRECT
from forecast_data import load_split
from scale_mix import MIX
from train_hybrid10 import train_teacher


def train(raw, root, r, gain=0.75):
    src = MIX / r
    out = root / r
    lines = np.load(src / "lines.npy")
    x, y, _ = inputs(load_split(raw, "train"), r, "fit", lines)
    with np.load(src / "global/initial.npz") as init:
        weights, mask = init["weights"], init["head_mask"]
    np.testing.assert_array_equal(mask[DIRECT:].sum(0), np.full(50, 32))
    out.mkdir(parents=True)
    np.save(out / "lines.npy", lines)
    seed = int(out.name[4:])
    train_teacher(
        MEM / out.parent.name / "ordinal",
        out / "global",
        seed,
        5,
        x,
        y[:, None] == np.arange(50) // 10,
        init=(weights, mask),
        direct_range=(DIRECT, gain),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    args = p.parse_args()
    train(args.raw, args.output, args.run)
