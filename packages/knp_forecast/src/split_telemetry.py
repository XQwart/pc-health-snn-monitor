"""Split the two longest complete minute sequences into train and test.

The longest sequence becomes train, the second longest becomes test.
Targets are next-minute deltas in original units; no scaling is applied.
Metrics constant throughout train are excluded from both splits.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def complete_segments(timestamps, complete):
    """Return [start, end) intervals, breaking at missing rows or time gaps."""
    indices = np.flatnonzero(complete)
    if not len(indices):
        return []
    breaks = (np.diff(indices) != 1) | (np.diff(timestamps[indices]) != 60_000)
    groups = np.split(indices, np.flatnonzero(breaks) + 1)
    return [(int(group[0]), int(group[-1]) + 1) for group in groups]


def split_telemetry(source, output):
    source, output = Path(source), Path(output)
    table = pq.ParquetFile(source).read()
    if "timestamp" not in table.column_names or len(table) < 2:
        raise ValueError("Expected a timestamp column and at least two rows")
    timestamp = table["timestamp"]
    if not pa.types.is_timestamp(timestamp.type) or timestamp.type.tz != "UTC":
        raise ValueError("Expected UTC timestamps")
    if timestamp.null_count:
        raise ValueError("Timestamps must not contain nulls")
    timestamps = (
        timestamp.cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()
    )
    if np.any(np.diff(timestamps) <= 0) or np.any(timestamps % 60_000):
        raise ValueError(
            "Timestamps must be unique, increasing, exact minute boundaries"
        )

    metrics, excluded = [], []
    complete = np.ones(len(table), dtype=np.bool_)
    for name in table.column_names:
        if name == "timestamp":
            continue
        column = table[name]
        if not (pa.types.is_integer(column.type) or pa.types.is_floating(column.type)):
            raise ValueError(f"Metric {name!r} must be numeric")
        valid = np.isfinite(column.to_numpy())
        if valid.any():
            metrics.append(name)
            complete &= valid
        else:
            excluded.append(name)
    if not metrics:
        raise ValueError("No observed metrics")
    segments = [
        pair
        for pair in complete_segments(timestamps, complete)
        if pair[1] - pair[0] >= 2
    ]
    # Equal-length sequences are ordered by their start time.
    segments.sort(key=lambda pair: (-(pair[1] - pair[0]), pair[0]))
    if len(segments) < 2:
        raise ValueError(
            "Need two complete sequences of at least two consecutive minutes"
        )

    train_start, train_end = segments[0]
    constant_metrics = {}
    for name in metrics:
        values = table[name].slice(train_start, train_end - train_start).to_numpy()
        if np.all(values == values[0]):
            constant_metrics[name] = float(values[0])
    metrics = [name for name in metrics if name not in constant_metrics]
    if not metrics:
        raise ValueError("All observed metrics are constant throughout train")

    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "source": str(source.resolve()),
        "node": (table.schema.metadata or {}).get(b"node", b"").decode(),
        "selection": "longest complete sequence = train; second longest = test",
        "sampling_seconds": 60,
        "metrics": metrics,
        "excluded_unobserved_metrics": excluded,
        "excluded_constant_train_metrics": constant_metrics,
        "target": "delta(t+1) = value(t+1) - value(t)",
        "target_alignment": "target timestamp is input time; target_timestamp is the next minute",
        "scaling": "none; original units",
        "imputation": "none",
        "splits": {},
    }
    for split, (start, end) in zip(("train", "test"), segments[:2]):
        sequence = table.select(["timestamp", *metrics]).slice(start, end - start)
        metadata = dict(table.schema.metadata or {})
        metadata.update({b"split": split.encode(), b"scaling": b"none"})
        sequence = sequence.replace_schema_metadata(metadata)
        pq.write_table(sequence, output / f"{split}.parquet", compression="zstd")

        targets = {
            "timestamp": sequence["timestamp"].slice(0, len(sequence) - 1),
            "target_timestamp": sequence["timestamp"].slice(1),
        }
        for metric in metrics:
            # Float64 subtraction avoids integer overflow and preserves fractional values.
            values = sequence[metric].to_numpy().astype(np.float64)
            targets[metric] = pa.array(np.diff(values))
        target_metadata = dict(metadata)
        target_metadata[b"target"] = b"value(t+1) - value(t); timestamp = input time"
        target_table = pa.table(targets).replace_schema_metadata(target_metadata)
        pq.write_table(
            target_table, output / f"{split}_targets.parquet", compression="zstd"
        )
        summary["splits"][split] = {
            "rows": len(sequence),
            "prediction_pairs": len(target_table),
            "start_utc": sequence["timestamp"][0].as_py().isoformat(),
            "end_utc_inclusive": sequence["timestamp"][-1].as_py().isoformat(),
            "data_file": f"{split}.parquet",
            "target_file": f"{split}_targets.parquet",
        }
    summary["test_precedes_train"] = segments[1][0] < segments[0][0]
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("data/minute_20-03/telemetry.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("data/train_test_20-03"))
    args = parser.parse_args()
    result = split_telemetry(args.input, args.output)
    print(f"Node: {result['node']}; metrics: {len(result['metrics'])}")
    print(f"Excluded unobserved metrics: {len(result['excluded_unobserved_metrics'])}")
    print(
        f"Excluded constant train metrics: {list(result['excluded_constant_train_metrics'])}"
    )
    print(json.dumps(result["splits"], indent=2, ensure_ascii=False))
