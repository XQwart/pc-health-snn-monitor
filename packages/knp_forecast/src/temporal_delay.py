"""Minute-clock KNP delay lines before the ten-tick Soft readout."""

import shutil
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_tree10 import prepare_fold
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND
from train_hybrid10 import initialize_width, train_teacher
from train_tree10 import NODES, targets

DUAL = Path("runs/dual_memory_full")
WIDTH = 336
LAGS = (0, 1, 3)
COUNTS = (42, 21, 21)


def delay_spec():
    lines = np.arange(WIDTH)
    taps = ah.AltAIPopulationSpec("taps", WIDTH * len(LAGS), 1, 0)
    projections = [
        ah.AltAIProjectionSpec(
            f"lag{lag}",
            "input",
            "taps",
            lines,
            lines + WIDTH * i,
            np.ones(WIDTH, int),
            delay=lag + 1,
        )
        for i, lag in enumerate(LAGS)
    ]
    return ah.AltAINetworkSpec(WIDTH, [taps], projections, "taps", 1)


def delayed(x):
    out = np.zeros((len(x), len(LAGS) * WIDTH), x.dtype)
    for i, lag in enumerate(LAGS):
        if lag < len(x):
            out[lag:, i * WIDTH : (i + 1) * WIDTH] = x[: len(x) - lag]
    return out


def initialize(seed, width):
    # Retain exactly the same 84 original source indices and weights per neuron.
    w, mask = initialize_width(seed, width)
    rng = np.random.default_rng([seed, 31042])
    new = np.zeros((len(LAGS) * WIDTH, width), w.dtype)
    edges = np.zeros_like(new, bool)
    offsets = np.repeat(np.arange(len(LAGS)) * WIDTH, COUNTS)
    for j in range(width):
        idx = rng.permutation(np.flatnonzero(mask[:, j]))
        new[idx + offsets, j] = w[idx, j]
        edges[idx + offsets, j] = True
    return new, edges


def prepare(dest):
    base = DUAL / dest.name
    prepare_fold(base, dest)
    src = dest / "ordinal"
    (src / "eval").mkdir()
    (src / "knp_workdir").mkdir()
    shutil.copyfile(
        base / "ordinal/knp_workdir/config.txt", src / "knp_workdir/config.txt"
    )
    graph = delay_spec()
    ah.save_altai_spec(graph, dest / "delays.npz")
    for split in ["fit", "cal", "val"] + (["test"] if dest.name == "f60" else []):
        x, y = load_data(base / "ordinal", split)
        mem = ah.run_knp_altai_network(graph, x, backend_path=str(DEFAULT_BACKEND))
        np.testing.assert_array_equal(mem, delayed(x))
        np.savez_compressed(
            src / "eval" / f"{split}_output_spikes.npz",
            knp_memory_spikes=mem,
            target_classes=y,
        )
        print(dest, split, len(x), "verified", flush=True)


def fit(out):
    src = out.parent / "ordinal"
    seed = int(out.name[-1])
    x, y = load_data(src, "fit")
    teacher = y[:, None] == np.arange(50) // 10
    train_teacher(src, out / "global", seed, 5, x, teacher, init=initialize(seed, 50))
    # Filter by the teacher only after constructing the complete time history.
    for i, (name, (keep, positive)) in enumerate(zip(NODES, targets(y))):
        s = seed + 1000 * i
        teacher = positive[keep, None] == (np.arange(20) >= 10)
        train_teacher(src, out / name, s, 5, x[keep], teacher, init=initialize(s, 20))
