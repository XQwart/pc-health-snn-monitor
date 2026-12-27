"""Half class-ranked and half random encoder bypass with fit-only diversity constraints."""

import argparse
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS
from encoder_skip import BASE, MEM, encoder, initialize, inputs
from evaluate_hybrid10 import dump
from forecast_data import load_split
from select_encoder_skip import MIN_SUPPORT, POOL, RANDOM, information
from train_hybrid10 import train_teacher

SELECTED = Path("runs/encoder_selected32")
LIMIT = 0.7
PER_METRIC = 2
HALF = 16


def choose(pool, eligible, metric, corr, rng):
    chosen = []
    counts = {}
    for candidates in (pool, np.setdiff1d(eligible, pool)):
        before = len(chosen)
        for i in rng.permutation(candidates):
            key = metric[i]
            if counts.get(key, 0) >= PER_METRIC or (
                chosen and np.any(np.abs(corr[i, chosen]) > LIMIT)
            ):
                continue
            chosen.append(i)
            counts[key] = counts.get(key, 0) + 1
            if len(chosen) - before == HALF:
                break
        if len(chosen) - before != HALF:
            raise ValueError("insufficient diverse channels")
    return np.array(chosen)


def select(spikes, y, labels, seed):
    scores, active = information(spikes, y)
    eligible = np.flatnonzero(np.minimum(active, len(y) - active) >= MIN_SUPPORT)
    pools = eligible[np.argsort(-scores[:, eligible], axis=1, kind="stable")[:, :POOL]]
    metric = [label.split(":")[0] for label in labels]
    corr = np.zeros((len(labels), len(labels)))
    corr[np.ix_(eligible, eligible)] = np.corrcoef(spikes[:, eligible], rowvar=False)
    rng = np.random.default_rng([seed, 24000, 16])
    ids = np.array(
        [choose(pools[j // 10], eligible, metric, corr, rng) for j in range(50)]
    )
    lines = np.unique(ids)
    direct = np.zeros((len(lines), 50), bool)
    direct[np.searchsorted(lines, ids), np.arange(50)[:, None]] = True
    _, (original, old) = initialize(seed, len(labels))
    extra = np.zeros(direct.shape, np.float32)
    extra.T[direct.T] = original[592:].T[old[592:].T]
    weights = np.vstack([original[:592], extra])
    mask = np.vstack([old[:592], direct])
    return lines, (weights, mask), ids, pools


def audit(spikes, labels, ids, pools):
    pairs = np.triu_indices(32, 1)
    correlations = []
    for j, row in enumerate(ids):
        if len(np.unique(row)) != 32 or not np.array_equal(
            np.isin(row, pools[j // 10]), np.arange(32) < HALF
        ):
            raise ValueError("invalid channel allocation")
        metrics = [labels[i].split(":")[0] for i in row]
        if np.unique(metrics, return_counts=True)[1].max() > PER_METRIC:
            raise ValueError("metric cap exceeded")
        x = spikes[:, row].astype(float)
        x -= x.mean(0)
        x /= np.linalg.norm(x, axis=0)
        correlations.extend(np.abs((x.T @ x)[pairs]))
    if not np.all(np.asarray(correlations) <= LIMIT + 1e-12):
        raise ValueError("correlation limit exceeded")
    return {
        "max_abs": float(np.max(correlations)),
        "mean_abs": float(np.mean(correlations)),
    }


def train(raw_dir, root, r):
    fold, name = r.split("/")
    seed = int(name[4:])
    labels = encoder(fold).labels()
    x, y, ts = inputs(load_split(raw_dir, "train"), r, "fit", slice(None))
    lines, (weights, mask), ids, pools = select(x[:, 592:], y, labels, seed)
    stats = audit(x[:, 592:], labels, ids, pools)
    with np.load(SELECTED / r / "selection.npz") as prev:
        np.testing.assert_array_equal(pools, prev["pools"])
    with np.load(BASE / r / "global/initial.npz") as base:
        np.testing.assert_array_equal(weights[:592], base["weights"])
        np.testing.assert_array_equal(mask[:592], base["head_mask"])
    for reference in (RANDOM, SELECTED):
        with np.load(reference / r / "global/initial.npz") as old:
            np.testing.assert_array_equal(
                weights.T[mask.T], old["weights"].T[old["head_mask"].T]
            )
    out = root / r
    out.mkdir(parents=True)
    np.save(out / "lines.npy", lines)
    np.savez_compressed(out / "selection.npz", ids=ids, pools=pools)
    dump(
        out / "selection.json",
        {
            "windows": len(y),
            "first": int(ts[0]),
            "last": int(ts[-1]),
            "limit": LIMIT,
            "per_metric": PER_METRIC,
            "distinct": len(lines),
            **stats,
        },
    )
    features = np.column_stack([x[:, :592], x[:, 592 + lines]])
    print(r, features.shape, stats, flush=True)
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
