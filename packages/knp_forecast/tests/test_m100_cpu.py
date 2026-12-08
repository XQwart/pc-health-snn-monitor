import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from altai_hardware import simulate_altai_network
from output_code import DeltaOutputCode
from telemetry_encoder import MetricCode, TelemetryEncoder
from torch_altai import export_to_altai_spec
from train_m100_cpu import (
    FEATURES, CpuSnn, fit_baselines, load_segments, make_pairs, score,
)


class CpuForecastDataTests(unittest.TestCase):
    def test_device_isolation_gap_and_original_target(self):
        table = pa.table({
            "device_id": ["b", "a", "a", "a", "a", "a"],
            "timestamp": [
                f"2022-04-01T00:{minute:02d}:00Z" for minute in [0, 0, 1, 3, 4, 5]
            ],
            "cpu_temp_c": [30., 10., 11., 20., 21., 21.],
            "cpu_util_pct": [50.] * 6,
            "mem_used_pct": [None, 40., 40., 40., None, 40.],
            "target_cpu_temp_c": [31., 12., 99., 22., 21., None],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.parquet"
            pq.write_table(table, path)
            segments = load_segments(path)

        self.assertEqual([(device, len(v)) for device, v in segments], [
            ("a", 2), ("a", 3), ("b", 1),
        ])
        baselines = fit_baselines(segments)
        self.assertEqual(baselines, {"a": 20., "b": 30.})
        encoder = TelemetryEncoder([
            MetricCode(FEATURES[0], (0.,), (0.5,)),
            MetricCode(FEATURES[1], (50.,), ()),
            MetricCode(FEATURES[2], (40.,), ()),
        ])
        inputs, delta = make_pairs(segments, baselines, encoder)
        np.testing.assert_array_equal(delta, [2., 2., 0.])
        np.testing.assert_array_equal(inputs[:, 1], [0, 0, 1])
        np.testing.assert_array_equal(inputs[:, 4], [1, 1, 0])

    def test_persistence(self):
        metrics = score(np.array([-3., 1.]), np.zeros(2))
        self.assertEqual(metrics["mae_c"], 2.)
        self.assertAlmostEqual(metrics["rmse_c"], np.sqrt(5.))
        self.assertEqual(metrics["nonzero_forecast_share"], 0.)

    def test_quantized_network_matches_exported_spikes(self):
        torch.manual_seed(42)
        code = DeltaOutputCode(["cpu_temp_c"], [(0.1, 0.2)])
        model = CpuSnn(5, code)
        model.to_qat()
        model.eval()
        inputs = np.random.default_rng(42).integers(0, 2, (32, 5), dtype=np.uint8)
        spec = export_to_altai_spec(n_inputs=5, output_layer=model.output, hidden_layer=model.hidden)
        simulated, _ = simulate_altai_network(spec, inputs)
        with torch.no_grad():
            predicted, _, spikes = model(torch.from_numpy(inputs).float())
        np.testing.assert_array_equal(spikes.numpy(), simulated)
        np.testing.assert_allclose(predicted.numpy(), simulated @ model.decoder.export_weights())


if __name__ == "__main__":
    unittest.main()
