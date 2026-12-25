"""Run an exported AltAINetworkSpec on KNP CPU or NumPy reference.

Used by the native classifier quantization/export step in a subprocess with
the KNP runtime library path configured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("knp", "numpy"), required=True)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--meta", default=None)
    args = parser.parse_args()

    import altai_hardware as ah

    spec = ah.load_altai_spec(args.spec)
    with np.load(args.input, allow_pickle=False) as data:
        input_spikes = np.asarray(data["input_spikes"], dtype=np.uint8)
    result: dict[str, np.ndarray] = {}
    if args.mode == "numpy":
        spikes, stats = ah.simulate_altai_network(spec, input_spikes)
        result["output_spikes"] = spikes.astype(np.uint8)
        if args.meta:
            Path(args.meta).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    else:
        import time

        t0 = time.perf_counter()
        spikes = ah.run_knp_altai_network(spec, input_spikes, backend_path=args.backend)
        elapsed = time.perf_counter() - t0
        result["output_spikes"] = spikes.astype(np.uint8)
        if args.meta:
            Path(args.meta).write_text(
                json.dumps(
                    {
                        "knp_eval_seconds": elapsed,
                        "n_samples": int(len(input_spikes)),
                        "us_per_sample": 1e6 * elapsed / max(len(input_spikes), 1),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    np.savez_compressed(args.output, **result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
