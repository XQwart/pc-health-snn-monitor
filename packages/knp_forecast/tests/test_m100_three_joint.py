"""Small deterministic tests without running Resource STDP."""

import json
import tempfile
import unittest
from pathlib import Path

import altai_hardware as ah
import numpy as np
from m100_three_joint import FEATURES, build_memory
from predict_m100_three import Predictor
from telemetry_encoder import MetricCode, TelemetryEncoder


class ThreeInputTest(unittest.TestCase):
    def test_stream_matches_memory_including_gaps_and_missing_values(self):
        enc = TelemetryEncoder(
            [MetricCode(name, (0.0,), (0.1, 0.2, 0.5, 1.0)) for name in FEATURES]
        )
        graph = build_memory(enc)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "encoder.json").write_text(json.dumps(enc.to_dict()))
            (directory / "baselines.json").write_text(json.dumps({"a": 42.0}))
            # Use a diagnostic lookup that returns the 12 Memory bits as an integer.
            np.save(directory / "winner.npy", np.arange(4096))
            model = Predictor(directory, "a")
            rng = np.random.default_rng(42)
            rows = np.round(rng.normal(size=(500, 3)), 1)
            rows[10:20, 1] = np.nan
            rows[100:120, 2] = np.nan
            for stream in (rows, rows[::-1]):
                model.reset()
                enc.reset()
                spikes = np.zeros((len(stream), enc.n_inputs), np.uint8)
                for i, row in enumerate(stream):
                    centered = row - [42.0, 0.0, 0.0]
                    spikes[i, enc.encode(dict(zip(FEATURES, centered)))] = 1
                expected, _ = ah.simulate_altai_network(graph, spikes)
                actual = [model.update(*row) for row in stream]
                np.testing.assert_array_equal(actual, expected @ (1 << np.arange(12)))


if __name__ == "__main__":
    unittest.main()
