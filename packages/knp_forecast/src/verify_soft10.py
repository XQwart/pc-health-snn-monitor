"""Check predictions from raw telemetry against the saved branch decisions."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from forecast_data import load_split
from native_classifier import runtime_env
from predict_hybrid10 import predict
from run_soft10 import RUNS, paired
from soft10 import scores


def verify(root, baseline, trees):
    checks = {}
    for run in RUNS:
        model = root / run
        source = baseline / run
        ranges = json.loads((source.parent / "ordinal/run.json").read_text())[
            "split_rows"
        ]
        gains = json.loads((model / "model.json").read_text())["gains"]
        for split in ["val", "test"] if run.startswith("f60") else ["val"]:
            data = paired(source, trees / run, split)
            raw = load_split(
                Path("data/train_test_20-03"), "train" if split == "val" else "test"
            )
            start = ranges[split][0]
            expected = scores(data["votes"][:128], data["bits"][:128], gains).argmax(1)
            actual = predict(model, raw.values[start : start + 128], raw.metrics)
            np.testing.assert_array_equal(actual, expected)
            checks[f"{run} {split}"] = {"windows": len(actual), "mismatches": 0}
    (root / "raw_check.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    env = runtime_env()
    if os.environ.get("LD_LIBRARY_PATH") != env[
        "LD_LIBRARY_PATH"
    ] and not os.environ.get("KNP_SOFT_ENV"):
        env["KNP_SOFT_ENV"] = "1"
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    verify(Path(sys.argv[1]), Path("runs/hybrid10_full"), Path("runs/tree10_full"))
