"""Three-channel M100 classifier. Run from experiments with the KNP 2.0 runtime."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import altai_hardware as ah
import numpy as np
import pyarrow.parquet as pq
from balanced_heating import schedule
from expansion256 import hidden_teacher
from homeostatic256 import balanced_top_two
from native_classifier import DEFAULT_BACKEND, build_fixed_memory, sparse_head_mask
from run_soft_joint import quantized
from telemetry_encoder import TelemetryEncoder
from train_hybrid10 import train_teacher
from train_tree10 import NODES, targets

FEATURES = ("cpu_temp_rel_c", "cpu_util_pct", "mem_used_pct")
BOUNDARIES = (0.5, 1.5, 3.0, 6.0)
CONFIG = Path("runs/hybrid10_full/f40/ordinal")
CUT = np.datetime64("2022-04-16T00:00", "m")


def dump(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item(),
        )
        + "\n"
    )


def read(data, part):
    cols = ("cpu_temp_c", *FEATURES[1:], "target_cpu_temp_c")
    t = pq.read_table(
        data / ("val.parquet" if part == "val" else "train.parquet"),
        columns=["device_id", "timestamp", *cols],
    )
    dev = t["device_id"].to_numpy().astype(str)
    ts = np.array(
        [v.removesuffix("Z") for v in t["timestamp"].to_pylist()], dtype="datetime64[m]"
    )
    v = np.column_stack([t[c].to_numpy() for c in cols]).astype(float)
    if part == "fit":
        # No fit label can see a measurement in calibration.
        keep = ts + np.timedelta64(1, "m") < CUT
    elif part == "cal":
        keep = (ts >= CUT) & (ts + np.timedelta64(1, "m") < np.datetime64("2022-04-19"))
    else:
        keep = ts + np.timedelta64(1, "m") < np.datetime64("2022-04-23")
    ix = np.flatnonzero(keep)
    ix = ix[np.lexsort((ts[ix], dev[ix]))]
    dev, ts, v = dev[ix], ts[ix], v[ix]
    if not len(ts) or np.any((dev[:-1] == dev[1:]) & (ts[:-1] == ts[1:])):
        raise ValueError("Empty split or duplicate timestamps")
    adjacent = (
        (dev[:-1] == dev[1:])
        & (np.diff(ts) == np.timedelta64(1, "m"))
        & np.isfinite(v[:-1, 3] + v[1:, 0])
    )
    np.testing.assert_allclose(
        v[:-1, 3][adjacent], v[1:, 0][adjacent], atol=1e-5, rtol=0
    )
    starts = np.r_[
        0,
        np.flatnonzero((dev[:-1] != dev[1:]) | (np.diff(ts) != np.timedelta64(1, "m")))
        + 1,
    ]
    return dev, ts, v, starts


def segments(raw, base):
    dev, ts, v, starts = raw
    for i, j in zip(starts, np.r_[starts[1:], len(ts)]):
        a = v[i:j, :3].copy()
        a[:, 0] -= base[dev[i]]
        yield i, j, a


def build_memory(enc):
    m = build_fixed_memory(enc)
    pop = ah.AltAIPopulationSpec(
        "memory", 12, m.thresholds, m.leaks, leak_rev=True, do_not_save=False
    )
    proj = ah.AltAIProjectionSpec(
        "input_to_memory", "input", "memory", m.pre, m.post, m.weight
    )
    return ah.AltAINetworkSpec(enc.n_inputs, [pop], [proj], "memory", 1)


def encode(raw, base, enc, graph):
    dev, ts, v, _ = raw
    z = np.empty((len(v), 12), bool)
    # A new KNP invocation resets Memory at device changes and telemetry gaps.
    for i, j, a in segments(raw, base):
        enc.reset()
        x = np.zeros((j - i, enc.n_inputs), np.uint8)
        for k, r in enumerate(a):
            x[k, enc.encode(dict(zip(FEATURES, r)))] = 1
        z[i:j] = ah.run_knp_altai_network(graph, x, backend_path=str(DEFAULT_BACKEND))
    valid = np.isfinite(v[:, 0]) & np.isfinite(v[:, 3])
    ix = np.flatnonzero(valid)
    ix = ix[np.lexsort((dev[ix], ts[ix]))]
    y = np.digitize(v[ix, 3] - v[ix, 0], BOUNDARIES)
    return {"x": z[ix], "y": y, "device": dev[ix], "ts": ts[ix]}


def init(n, width, count, seed):
    mask = sparse_head_mask(n, width, count, seed)
    w = np.random.default_rng(seed).uniform(-0.05, 0.05, mask.shape).astype("f")
    return w * mask, mask


def train_head(out, name):
    with np.load(out / "sample.npz") as s:
        x, y = s["features"], s["y"]
    seed = 0
    if name == "global":
        teacher = y[:, None] == np.arange(50) // 10
    else:
        k = NODES.index("heating" if name == "balanced" else name)
        seed += k * 1000
        keep, positive = targets(y)[k]
        x = x[keep]
        teacher = positive[keep, None] == (np.arange(20) >= 10)
    width = teacher.shape[1]
    direct = init(12, width, 12, seed)
    extra = init(256, width, 8, seed + 12000)
    params = tuple(np.vstack(pair) for pair in zip(direct, extra))
    train_teacher(
        CONFIG,
        out / name,
        seed,
        5,
        x,
        teacher,
        init=params,
        epoch_indices=schedule(y) if name == "balanced" else None,
    )
    return name


def fit(data, out):
    out.mkdir(parents=True, exist_ok=False)
    raw = read(data, "fit")
    dev, ts, v, _ = raw
    base = {str(d): float(np.nanmedian(v[dev == d, 0])) for d in np.unique(dev)}
    enc = TelemetryEncoder.fit(
        [dict(zip(FEATURES, a.T)) for _, _, a in segments(raw, base)],
        FEATURES,
        n_level_neurons=16,
        delta_quantiles=(0.1, 0.5, 0.8, 0.95),
    )
    graph = build_memory(enc)
    dump(out / "encoder.json", enc.to_dict())
    dump(out / "baselines.json", base)
    ah.save_altai_spec(graph, out / "memory.npz")
    print("encoding fit", len(ts), flush=True)
    full = encode(raw, base, enc, graph)
    np.savez_compressed(out / "fit.npz", **full)
    rng = np.random.default_rng(42)
    # Keep every >=3°C event. Limit repeated easy cases in the STDP replay.
    ids = []
    for c, cap in enumerate((6000, 3000, 1500, None, None)):
        pool = np.flatnonzero(full["y"] == c)
        ids.extend(
            pool
            if cap is None
            else rng.choice(pool, min(cap, len(pool)), replace=False)
        )
    ids = np.sort(ids)
    x, y = full["x"][ids], full["y"][ids]
    print("STDP replay", np.bincount(y), flush=True)
    train_teacher(
        CONFIG,
        out / "hidden",
        9000,
        5,
        x,
        hidden_teacher(y),
        ticks=1,
        init=init(12, 256, 6, 9000),
        reward_fn=balanced_top_two,
    )
    w = quantized(out / "hidden", 5)
    currents = x.astype(np.int32) @ w
    t = np.array(
        [
            np.quantile(a, q, method="higher") + 1
            for a, q in zip(currents.T, np.tile([0.80, 0.90, 0.95, 0.98], 64))
        ]
    )
    np.savez_compressed(out / "hidden.npz", w=w, t=t)
    np.savez_compressed(
        out / "sample.npz", indices=ids, features=np.c_[x, currents >= t], y=y
    )
    fit_heads(out)


def fit_heads(out):
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [
            pool.submit(train_head, out, name)
            for name in ("global", "balanced", "heating", "strong", "low", "high")
        ]
        for task in tasks:
            print("trained", task.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fit(args.data, args.out)
