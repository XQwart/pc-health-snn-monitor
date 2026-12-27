"""Inventory future complete minutes without deriving labels or fitting anything."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

APRIL_MD5 = "1cd2ade092c286b9102ecacd24ba0289"


def utc(ts):
    return str(np.datetime64(int(ts), "ms").astype("datetime64[m]")) + "Z"


def coverage(timestamps):
    ts = np.unique(timestamps)
    segments = np.split(ts, np.flatnonzero(np.diff(ts) != 60000) + 1) if len(ts) else []
    return {
        "minutes": len(ts),
        "windows": len(ts) - len(segments),
        "segments": len(segments),
        "longest": max(map(len, segments), default=0),
        "periods": [[utc(s[0]), utc(s[-1]), len(s)] for s in segments if len(s) > 1],
    }


def april(path, metrics):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != APRIL_MD5:
            raise ValueError("unexpected April archive")
    present = {m: set() for m in metrics}
    with tarfile.open(path) as tar:
        for member in tar:
            parts = Path(member.name).parts
            if (
                len(parts) != 4
                or parts[1] != "plugin=ipmi_pub"
                or not member.name.endswith(".parquet")
            ):
                continue
            metric = parts[2].removeprefix("metric=")
            if metric not in present:
                continue
            data = pq.ParquetFile(io.BytesIO(tar.extractfile(member).read()))
            for batch in data.iter_batches(columns=["timestamp", "node", "value"]):
                rows = batch.filter(pc.equal(batch["node"], "979"))
                ts = rows["timestamp"].cast("int64").to_numpy()
                valid = np.isfinite(rows["value"].to_numpy()) & (ts % 60000 == 0)
                present[metric].update(map(int, ts[valid]))
    common = set.intersection(*present.values())
    return {
        "md5": APRIL_MD5,
        "missing": [k for k, v in present.items() if not v],
        **coverage(sorted(common)),
    }


def inventory(raw, archive):
    train = raw / "train.parquet"
    metrics = json.loads((raw / "summary.json").read_text())["metrics"]
    end = (
        pq.read_table(train, columns=["timestamp"])["timestamp"]
        .cast("int64")
        .to_numpy()
        .max()
    )
    march = pq.read_table(
        raw.parent / "minute_20-03/telemetry.parquet", columns=["timestamp", *metrics]
    )
    ts = march["timestamp"].cast("int64").to_numpy()
    valid = np.logical_and.reduce([np.isfinite(march[m].to_numpy()) for m in metrics])
    other = raw.parent / "m100_apr2022"
    return {
        "train_end": utc(end),
        "node": "979",
        "required": len(metrics),
        "march": coverage(ts[valid & (ts > end)]),
        "april_2020": april(archive, metrics),
        "april_2022_matching_names": {
            p.name: len(set(metrics) & set(pq.read_schema(p).names))
            for p in sorted(other.glob("*.parquet"))
        },
    }


if __name__ == "__main__":
    print(json.dumps(inventory(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
