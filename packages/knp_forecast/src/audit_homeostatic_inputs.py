"""Reconstruct CPU labels and KNP memory on the original temporal splits."""

import re

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from evaluate_hybrid10 import dump
from forecast_data import load_split, rows_as_segment
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND, build_fixed_memory
from run_epoch_quantized import MEM
from telemetry_encoder import MetricCode, TelemetryEncoder

BOUNDARIES = (0.5, 1.5, 3.0, 6.0)


def targets(values, metrics):
    indices = [
        i for i, k in enumerate(metrics) if re.fullmatch(r"p[01]_core[0-9]+_temp", k)
    ]
    if len(indices) != 32 or len(set(metrics)) != len(metrics):
        raise ValueError("expected 32 distinct CPU sensors")
    t = values[:, indices].mean(axis=1, dtype=np.float64)
    if not np.isfinite(t).all():
        raise ValueError("invalid temperatures")
    return np.digitize(np.diff(t), BOUNDARIES)


def bounds(fold, n, m):
    pct = int(fold[1:])
    fit = round(n * pct / 100)
    cal = round(n * (pct + 20) / 100)
    end = round(n * {40: 70, 50: 80, 60: 100}[pct] / 100)
    limits = {"fit": (0, fit), "cal": (fit, cal), "val": (cal, end)}
    if pct == 60:
        limits["test"] = (0, m)
    return limits


def raw_splits(raw):
    train, test = (load_split(raw, k) for k in ("train", "test"))
    if train.metrics != test.metrics or test.timestamps[-1] >= train.timestamps[0]:
        raise ValueError("unexpected chronology or schema")
    return train, test


def rebuild_encoder(train, stop):
    initial = TelemetryEncoder.fit(
        [rows_as_segment(train, slice(0, stop))],
        train.metrics,
        n_level_neurons=16,
        delta_quantiles=(0.1, 0.5, 0.8, 0.95),
    )
    return TelemetryEncoder(
        [
            MetricCode(c.name, c.centers, tuple(sorted(set(c.delta_thresholds))))
            for c in initial.codes
        ]
    )


def check_fold(root, fold, train, test):
    src = MEM / fold / "ordinal"
    limits = bounds(fold, train.rows, test.rows)
    stop = limits["cal"][1]
    encoder = rebuild_encoder(train, stop)
    if encoder.to_dict() != read(root / fold / "ordinal/encoder.json"):
        raise ValueError(f"{fold}: encoder differs")
    graph = ah.load_altai_spec(root / fold / "memory.npz")
    fixed = build_fixed_memory(encoder)
    for k in ("pre", "post", "weight"):
        np.testing.assert_array_equal(
            getattr(fixed, k), getattr(graph.projections[0], k)
        )
    pop = graph.population("memory")
    np.testing.assert_array_equal(pop.activation_threshold, fixed.thresholds)
    np.testing.assert_array_equal(pop.potential_leak, fixed.leaks)
    result = {"encoder_rows": stop, "windows": {}}
    for split, (i, j) in limits.items():
        data = test if split == "test" else train
        y = targets(data.values[i:j], data.metrics)
        m, labels = load_data(src, split)
        np.testing.assert_array_equal(y, labels[: len(y)])
        with np.load(src / f"{split}_events.npz") as z:
            np.testing.assert_array_equal(
                z["timestamps"][: len(y)], data.timestamps[i : j - 1]
            )
            np.testing.assert_array_equal(z["classes"][: len(y)], y)
        encoder.reset()
        x = np.zeros((len(y), encoder.n_inputs), np.uint8)
        for k, row in enumerate(data.values[i : j - 1]):
            x[k, encoder.encode(dict(zip(data.metrics, row.tolist())))] = 1
        actual = ah.run_knp_altai_network(graph, x, backend_path=str(DEFAULT_BACKEND))
        np.testing.assert_array_equal(actual, m[: len(y)])
        result["windows"][split] = len(y)
        print(fold, split, len(y), "labels and memory OK", flush=True)
    dump(root / fold / "input_check.json", result)


def check_inputs(root, raw):
    train, test = raw_splits(raw)
    for fold in ["f40", "f50", "f60"]:
        check_fold(root, fold, train, test)
