import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import altai_hardware as ah
from inference_server import CpuInference, FEATURES, PredictRequest
from m100_hybrid_inputs import CpuWindowHistory, cpu_windows


def write_fixture_bundle(path: Path) -> None:
    """Write a tiny core: a relative-temperature up-spike predicts +0.75 °C."""
    spec = ah.AltAINetworkSpec(
        n_inputs=len(FEATURES),
        populations=[ah.AltAIPopulationSpec("output", 2, 1, 0)],
        projections=[ah.AltAIProjectionSpec("direct", "input", "output", [0], [0], [1])],
        output_pop="output",
    )
    run = {
        "branch": "m100_cpu_hybrid_v2",
        "input_features": FEATURES,
        "target": "cpu_temp_c",
        "horizon_minutes": 1,
        "cpu_t_base_c": {"m100-test": 50.0},
        "window": 16,
        "d_scale": [1.0, 1.0, 1.0],
        "fill": [0.0, 0.0, 0.0],
        "level_scale": [1.0, 1.0, 1.0],
        "host_spike_thresholds": [0.5],
    }
    (path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    ah.save_altai_spec(spec, path / "altai_spec.npz")
    np.savez_compressed(path / "hybrid_host_meta.npz", dec_weights=[0.75, -0.75])


class InferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bundle = Path(tmp.name)
        write_fixture_bundle(bundle)
        self.fail_runner = False

        def runner(spec, spikes):
            if self.fail_runner:
                raise RuntimeError("runtime failure")
            return ah.simulate_altai_network(spec, spikes)[0]

        with patch("inference_server.ort.InferenceSession") as session:
            session.return_value.run.side_effect = lambda _, inputs: [inputs["window_inputs"][:, :, 0, -1, None]]
            self.model = CpuInference(bundle, "test-fixture", runner)

    def predict(
        self, minute, *, device="pc1", cpu=50.0, relative=0.0, history_reset=False
    ):
        return self.model.predict(PredictRequest.model_validate({
            "device_id": device,
            "timestamp": f"2022-04-06T10:{minute:02d}:00Z",
            "features": {"cpu_temp_c": cpu, "cpu_temp_rel_c": relative, "cpu_temp_delta_5m": 0},
            "history_reset": history_reset,
        }))

    def test_device_history_gap_and_reset(self):
        self.assertEqual(self.predict(0).pred_cpu_temp_c, 50.0)
        self.assertEqual(self.predict(1, device="pc2", relative=2).pred_cpu_temp_c, 50.0)
        result = self.predict(1, relative=2)
        self.assertEqual(result.pred_cpu_temp_c, 50.75)
        self.assertEqual(result.target_timestamp.minute, 2)
        self.assertEqual(self.predict(1, relative=2), result)
        self.assertEqual(self.predict(3, relative=4).pred_cpu_temp_c, 50.0)
        self.model.reset("pc1")
        self.assertEqual(self.predict(4, relative=6).pred_cpu_temp_c, 50.0)
        self.assertEqual(self.predict(5, relative=8, history_reset=True).pred_cpu_temp_c, 50.0)

    def test_stored_baseline_and_stale_timestamp(self):
        self.predict(0, device="m100-test", relative=None)
        self.assertEqual(self.predict(1, device="m100-test", cpu=52, relative=None).pred_cpu_temp_c, 52.75)
        with self.assertRaises(HTTPException) as error:
            self.predict(0, device="m100-test", relative=None)
        self.assertEqual(error.exception.status_code, 409)

    def test_failed_runtime_does_not_advance_history(self):
        self.predict(0)
        self.fail_runner = True
        with self.assertRaises(RuntimeError):
            self.predict(1, relative=2)
        self.fail_runner = False
        self.assertEqual(self.predict(1, relative=2).pred_cpu_temp_c, 50.75)

    def test_streaming_window_matches_batch_with_long_missing_streak(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(55, len(FEATURES))).astype(np.float32)
        values[:3, 0] = np.nan
        values[2:40, 1] = np.nan
        values[15, 2] = np.nan
        window = 16
        fill = np.array([3, 2, 1], np.float32)
        d_scale = np.array([0.75, 2, 1], np.float32)
        level_scale = np.array([2, 3, 4], np.float32)

        batch = cpu_windows(values, np.arange(len(values)), d_scale, fill, level_scale, window)
        history = None
        for i, row in enumerate(values):
            history = CpuWindowHistory.advance(history, row, fill, window)
            np.testing.assert_array_equal(history.as_input(d_scale, level_scale)[0], batch[i])


if __name__ == "__main__":
    unittest.main()
