"""Subsystem memory topology and encoder variants for the 84-metric model."""

import numpy as np
from output_code import DeltaOutputCode
from telemetry_encoder import MetricCode, TelemetryEncoder

GROUPS = ("cooling", "dimm", "gpu", "p0", "p1", "power")


def metric_group(name):
    if name == "ambient" or name.startswith("fan"):
        return "cooling"
    if name.startswith("dimm"):
        return "dimm"
    if name.startswith("gpu"):
        return "gpu"
    if name.startswith("p0_"):
        return "p0"
    if name.startswith("p1_"):
        return "p1"
    if name.startswith(("ps0_", "ps1_")) or name in ("total_power", "pcie"):
        return "power"
    raise ValueError(f"Unknown metric group: {name}")


def make_codes(segment, metrics, fit_deltas, variant):
    if variant not in ("grouped", "sensitive", "revised"):
        raise ValueError(f"Unknown variant: {variant}")
    base = TelemetryEncoder.fit([segment], metrics)
    code = DeltaOutputCode.from_encoder(base)
    encoder = base
    if variant != "grouped":
        sensitive = TelemetryEncoder.fit(
            [segment], metrics, delta_quantiles=(0.1, 0.5, 0.8, 0.95)
        )
        encoder = TelemetryEncoder(
            [
                MetricCode(c.name, c.centers, tuple(sorted(set(c.delta_thresholds))))
                for c in sensitive.codes
            ],
            field_radius=base.field_radius,
            delta_tolerance=base.delta_tolerance,
        )
        if variant == "revised":
            code = DeltaOutputCode.from_encoder(encoder)
    return encoder, code.fit_values(fit_deltas)


def grouped_masks(encoder, code):
    count = len(encoder.codes)
    if tuple(c.name for c in encoder.codes) != tuple(code.metrics):
        raise ValueError("Encoder and output metrics differ")
    in_metric = np.concatenate(
        [np.full(c.size, i, dtype=int) for i, c in enumerate(encoder.codes)]
    )
    delta = np.concatenate(
        [
            np.array([False] * len(c.centers) + [True] * (2 * len(c.delta_thresholds)))
            for c in encoder.codes
        ]
    )
    h_metric = np.tile(np.arange(count), 4)
    h_metric = np.concatenate([h_metric, np.full(48, -1)])
    roles = np.concatenate([np.repeat(np.arange(4), count), np.tile(np.arange(8), 6)])
    mask_h = np.zeros((len(h_metric), encoder.n_inputs), dtype=bool)
    for i, m in enumerate(h_metric[: 4 * count]):
        mask_h[i] = (in_metric == m) & delta
    groups = np.array([GROUPS.index(metric_group(c.name)) for c in encoder.codes])
    for group in range(6):
        mask_h[4 * count + group * 8 : 4 * count + (group + 1) * 8] = delta & (
            groups[in_metric] == group
        )
    mask_o = np.zeros((code.n_outputs, encoder.n_inputs + len(h_metric)), dtype=bool)
    for i, m in enumerate(code.metric_of_output()):
        mask_o[i, : encoder.n_inputs] = in_metric == m
        mask_o[i, encoder.n_inputs :] = (h_metric == m) | (h_metric == -1)
    return mask_h, mask_o, np.stack([h_metric, roles])


def init_groups(layer, encoder):
    start = 4 * len(encoder.codes)
    offset = 0
    layer.weight[start : start + 48].zero_()
    for c in encoder.codes:
        group = GROUPS.index(metric_group(c.name))
        n = len(c.delta_thresholds)
        begin = offset + len(c.centers)
        for role in range(8):
            row = start + group * 8 + role
            sign = 1 if role % 2 == 0 else -1
            magnitude = 0.15 + 0.05 * role
            layer.weight[row, begin : begin + n] = sign * magnitude
            layer.weight[row, begin + n : begin + 2 * n] = -sign * magnitude
            layer.bias[row] = -0.1
            layer.threshold[row] = 1.0
        offset += c.size


def ordered_batches(start, stop, length, batch_size):
    """Yield window starts in contiguous streams, keeping stream slots stable."""
    if length <= 0 or batch_size <= 0 or stop < start:
        raise ValueError('invalid range, window length or batch size')
    n_windows = (stop - start) // length
    base, extra = divmod(n_windows, batch_size)
    sizes = [base + (i < extra) for i in range(batch_size)]
    offsets = np.cumsum([0] + sizes[:-1]).tolist()
    for step in range(base + bool(extra)):
        yield [start + (offset + step) * length
               for offset, size in zip(offsets, sizes) if step < size]


def select_peers(x, targets, in_metric, is_delta, out_metric, k, method, seed):
    """Choose k external delta channels per metric using aligned fit pairs only.

    x[t] encodes observations through t, targets[t] encodes the change t -> t+1.
    For binary channels Pearson correlation is the phi coefficient.
    """
    x, targets = np.asarray(x), np.asarray(targets)
    in_metric, out_metric = np.asarray(in_metric), np.asarray(out_metric)
    is_delta = np.asarray(is_delta, dtype=bool)
    if (x.ndim != 2 or targets.ndim != 2 or len(x) != len(targets) or not len(x)
            or in_metric.shape != (x.shape[1],) or is_delta.shape != in_metric.shape
            or out_metric.shape != (targets.shape[1],)):
        raise ValueError("Expected aligned fit pairs and matching channel maps")
    if k <= 0 or method not in ("predictive", "random"):
        raise ValueError("Expected positive peer count and predictive or random selection")
    channels = np.flatnonzero(is_delta)
    chosen = np.zeros((targets.shape[1], x.shape[1]), dtype=bool)
    rng = np.random.default_rng(seed)
    if method == "predictive":
        def normalized(values):
            centered = values.astype(np.float64) - values.mean(axis=0, dtype=np.float64)
            norm = np.linalg.norm(centered, axis=0)
            return centered / np.where(norm > 0, norm, 1.0)

        strength = np.abs(normalized(targets).T @ normalized(x[:, channels]))
    for metric in np.unique(out_metric):
        rows = np.flatnonzero(out_metric == metric)
        candidates = np.flatnonzero(in_metric[channels] != metric)
        if k > len(candidates):
            raise ValueError(f"Only {len(candidates)} external delta channels for metric {metric}")
        if method == "predictive":
            score = strength[rows].max(axis=0)
            order = np.argsort(-score[candidates], kind="stable")
            keep = candidates[order[:k]]
        else:
            keep = rng.choice(candidates, size=k, replace=False)
        chosen[np.ix_(rows, channels[keep])] = True
    return chosen
