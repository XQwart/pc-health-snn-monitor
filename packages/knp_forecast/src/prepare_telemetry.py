"""Select an M100 node by coverage and build an unfilled UTC minute table.

Run from the project root:
    venv/bin/python src/prepare_telemetry.py --input year_month=20-03 \
        --output data/minute_20-03
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def month_grid(source):
    year, month = source.name.removeprefix("year_month=").split("-")
    year, month = 2000 + int(year), int(month)
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    return start_ms, end_ms, (end_ms - start_ms) // 60_000


def boundary_rows(batch, start_ms, end_ms):
    """Keep exact minute boundaries inside the requested UTC month."""
    timestamp = batch.column("timestamp")
    # M100 timestamps have millisecond resolution and UTC timezone.
    timestamp = timestamp.cast(pa.timestamp("ms", tz="UTC"), safe=True)
    millis = pc.fill_null(timestamp.cast(pa.int64()), -1).to_numpy()
    mask = (millis >= start_ms) & (millis < end_ms) & (millis % 60_000 == 0)
    return batch.filter(pa.array(mask)), ((millis[mask] - start_ms) // 60_000)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank_nodes(metrics, start_ms, end_ms, minutes, output):
    """Scan in batches; keep only minute-presence masks in memory."""
    counts = {}
    metric_counts = {}
    worst = {}
    with (output / "node_metric_coverage.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["node", "metric", "observed_minutes", "expected_minutes", "coverage_pct"]
        )
        for number, (metric, files) in enumerate(metrics.items(), 1):
            present = {}
            for file in files:
                for batch in pq.ParquetFile(file).iter_batches(
                    batch_size=65_536,
                    columns=["timestamp", "node", "value"],
                    use_threads=False,
                ):
                    batch, indices = boundary_rows(batch, start_ms, end_ms)
                    if not len(batch):
                        continue
                    valid = pc.fill_null(pc.is_finite(batch.column("value")), False)
                    valid = pc.and_(valid, pc.is_valid(batch.column("node")))
                    indices = indices[valid.to_numpy(zero_copy_only=False)]
                    nodes = pc.dictionary_encode(batch.column("node").filter(valid))
                    codes = nodes.indices.to_numpy(zero_copy_only=False)
                    for code, node in enumerate(nodes.dictionary.to_pylist()):
                        if node not in present:
                            present[node] = np.zeros(minutes, dtype=np.bool_)
                        present[node][indices[codes == code]] = True
            for node, mask in present.items():
                if node not in counts:
                    counts[node] = np.zeros(minutes, dtype=np.uint32)
                    metric_counts[node] = 0
                    worst[node] = minutes
                counts[node] += mask
                observed = int(mask.sum())
                metric_counts[node] += 1
                worst[node] = min(worst[node], observed)
                writer.writerow(
                    [node, metric, observed, minutes, 100 * observed / minutes]
                )
            stream.flush()
            print(
                f"Coverage {number}/{len(metrics)}: {metric}, {len(present)} nodes",
                flush=True,
            )
    rows = []
    for node, count in counts.items():
        observed = int(count.sum())
        rows.append(
            {
                "node": node,
                "metrics_present": metric_counts[node],
                "complete_minutes": int(np.count_nonzero(count == len(metrics))),
                "observed_cells": observed,
                "expected_cells": minutes * len(metrics),
                "coverage_pct": 100 * observed / (minutes * len(metrics)),
                "worst_metric_minutes": worst[node]
                if metric_counts[node] == len(metrics)
                else 0,
            }
        )
    if not rows:
        raise ValueError(
            "No finite measurements at exact minute boundaries in this UTC month"
        )
    rows.sort(
        key=lambda row: (-row["complete_minutes"], -row["observed_cells"], row["node"])
    )
    write_csv(output / "node_coverage.csv", rows)
    return rows


def build_node(metrics, node, start_ms, end_ms, minutes, output):
    timestamps = np.arange(start_ms, end_ms, 60_000, dtype=np.int64)
    columns = {"timestamp": pa.array(timestamps, type=pa.timestamp("ms", tz="UTC"))}
    reports = []
    for number, (metric, files) in enumerate(metrics.items(), 1):
        low = np.full(minutes, np.inf)
        high = np.full(minutes, -np.inf)
        row_counts = np.zeros(minutes, dtype=np.int64)
        valid_counts = np.zeros(minutes, dtype=np.int64)
        scanner = ds.dataset([str(file) for file in files], format="parquet").scanner(
            columns=["timestamp", "value"],
            filter=ds.field("node") == node,
            batch_size=65_536,
            batch_readahead=1,
            fragment_readahead=1,
            use_threads=False,
        )
        source_rows = boundary_count = invalid_count = 0
        for batch in scanner.to_batches():
            source_rows += len(batch)
            batch, indices = boundary_rows(batch, start_ms, end_ms)
            values = batch.column("value").to_numpy(zero_copy_only=False)
            valid = np.isfinite(values)
            boundary_count += len(batch)
            invalid_count += int((~valid).sum())
            np.add.at(row_counts, indices, 1)
            np.add.at(valid_counts, indices[valid], 1)
            np.minimum.at(low, indices[valid], values[valid])
            np.maximum.at(high, indices[valid], values[valid])
        conflicts = (valid_counts > 0) & (low != high)
        observed = (valid_counts > 0) & ~conflicts
        values = np.where(observed, low, np.nan)
        columns[metric] = pa.array(values, mask=~observed)
        reports.append(
            {
                "metric": metric,
                "source_rows": source_rows,
                "boundary_rows_in_month": boundary_count,
                "invalid_boundary_rows": invalid_count,
                "duplicate_minutes": int(np.count_nonzero(row_counts > 1)),
                "extra_duplicate_rows": int(np.maximum(row_counts - 1, 0).sum()),
                "conflicting_minutes": int(conflicts.sum()),
                "observed_minutes": int(observed.sum()),
                "missing_minutes": int((~observed).sum()),
                "coverage_pct": 100 * int(observed.sum()) / minutes,
            }
        )
        print(f"Build {number}/{len(metrics)}: {metric}", flush=True)
    table = pa.table(columns).replace_schema_metadata(
        {
            "node": node,
            "sampling": "Exact UTC minute boundaries; no imputation",
            "duplicates": "Equal finite values collapsed; conflicting finite values set to null",
        }
    )
    pq.write_table(table, output / "telemetry.parquet", compression="zstd")
    write_csv(output / "metric_quality.csv", reports)
    return table, reports


def prepare(source, output, node=None):
    source, output = Path(source), Path(output)
    start_ms, end_ms, minutes = month_grid(source)
    plugin = source / "plugin=ipmi_pub"
    metrics = {
        path.name.removeprefix("metric="): sorted(path.glob("*.parquet"))
        for path in sorted(plugin.glob("metric=*"))
        if path.is_dir()
    }
    if not metrics or any(not files for files in metrics.values()):
        raise ValueError(f"Expected metric=*/files.parquet under {plugin}")
    output.mkdir(parents=True, exist_ok=False)
    rankings = None
    if node is None:
        rankings = rank_nodes(metrics, start_ms, end_ms, minutes, output)
        node = rankings[0]["node"]
        print(f"Selected node: {node}; top coverage: {rankings[0]}", flush=True)
    table, reports = build_node(metrics, node, start_ms, end_ms, minutes, output)
    complete = np.ones(minutes, dtype=np.bool_)
    any_observed = np.zeros(minutes, dtype=np.bool_)
    for metric in metrics:
        valid = table.column(metric).is_valid().to_numpy()
        complete &= valid
        any_observed |= valid
    indices = np.flatnonzero(any_observed)
    if not len(indices):
        raise ValueError(f"Node {node!r} has no usable minute measurements")
    summary = {
        "source": str(source.resolve()),
        "node": node,
        "selection": "most complete minutes, then most observed cells; finite boundary values"
        if rankings
        else "explicit node",
        "selection_note": "Coverage ranking collapses timestamps; conflicting values are checked in the selected node table",
        "start_utc": datetime.fromtimestamp(start_ms / 1000, timezone.utc).isoformat(),
        "end_utc_exclusive": datetime.fromtimestamp(
            end_ms / 1000, timezone.utc
        ).isoformat(),
        "minutes": minutes,
        "metrics": len(metrics),
        "complete_minutes": int(complete.sum()),
        "minutes_with_any_value": int(any_observed.sum()),
        "first_observed_utc": table.column("timestamp")[int(indices[0])]
        .as_py()
        .isoformat(),
        "last_observed_utc": table.column("timestamp")[int(indices[-1])]
        .as_py()
        .isoformat(),
        "observed_cells": sum(row["observed_minutes"] for row in reports),
        "missing_cells": sum(row["missing_minutes"] for row in reports),
        "conflicting_minutes_by_metric_sum": sum(
            row["conflicting_minutes"] for row in reports
        ),
        "top_nodes": rankings[:10] if rankings else None,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Single year_month=YY-MM directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--node", help="Explicit node; omit to compare coverage across nodes"
    )
    args = parser.parse_args()
    prepare(args.input, args.output, args.node)
