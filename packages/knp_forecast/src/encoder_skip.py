"""Sparse encoder bypass into the native Global WTA head."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds, targets
from compare_tree10 import RUNS
from competitive256 import global_init
from forecast_data import load_split
from native_classifier import sparse_head_mask
from run_specialist_wta import BASE, MEM, features
from telemetry_encoder import TelemetryEncoder
from train_hybrid10 import train_teacher

FANIN = 32


def initialize(seed, size):
    w, mask = global_init(seed)
    direct = sparse_head_mask(size, 50, FANIN, seed + 24000)
    lines = np.flatnonzero(direct.any(1))
    extra = (
        np.random.default_rng(seed + 24000)
        .uniform(-0.05, 0.05, direct.shape)
        .astype(np.float32)
    )
    return lines, (
        np.vstack([w, (extra * direct)[lines]]),
        np.vstack([mask, direct[lines]]),
    )


def encoder(fold):
    return TelemetryEncoder.from_dict(
        json.loads((BASE / fold / "ordinal/encoder.json").read_text())
    )


def encode(enc, lines, values, metrics):
    if tuple(c.name for c in enc.codes) != tuple(metrics):
        raise ValueError("unexpected metric order")
    enc.reset()
    spikes = np.zeros((len(values), enc.n_inputs), np.uint8)
    for i, row in enumerate(values):
        spikes[i, enc.encode(dict(zip(metrics, row.tolist())))] = 1
    return spikes[:, lines]


def inputs(raw, r, split, lines):
    fold = r.split("/")[0]
    start, end = bounds(fold, raw.rows, raw.rows)[split]
    x, y = features(BASE / r, split)
    np.testing.assert_array_equal(targets(raw.values[start:end], raw.metrics), y)
    direct = encode(encoder(fold), lines, raw.values[start : end - 1], raw.metrics)
    return np.column_stack([x, direct]), y, raw.timestamps[start : end - 1]


def train(raw_dir, root, r):
    fold, name = r.split("/")
    seed = int(name[4:])
    out = root / r
    out.mkdir(parents=True)
    lines, init = initialize(seed, encoder(fold).n_inputs)
    with np.load(BASE / r / "global/initial.npz") as old:
        np.testing.assert_array_equal(init[0][:592], old["weights"])
        np.testing.assert_array_equal(init[1][:592], old["head_mask"])
    np.save(out / "lines.npy", lines)
    x, y, _ = inputs(load_split(raw_dir, "train"), r, "fit", lines)
    print(r, x.shape, flush=True)
    train_teacher(
        MEM / fold / "ordinal",
        out / "global",
        seed,
        5,
        x,
        y[:, None] == np.arange(50) // 10,
        init=init,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    args = p.parse_args()
    train(args.raw, args.output, args.run)
