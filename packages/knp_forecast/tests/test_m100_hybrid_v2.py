import unittest

import numpy as np
import torch

from hybrid_model import build_hybrid_inputs
from m100_hybrid_inputs import cpu_windows
from output_code import DeltaOutputCode
from train_torch_altai import EndToEndHybridV2


class CpuHybridV2Tests(unittest.TestCase):
    def test_windows_match_v2_and_keep_relative_temperature_level(self):
        values = np.array([[np.nan, 40, 50], [2, 45, np.nan], [3, 60, 55]], np.float32)
        fill = np.array([0, 40, 50], np.float32)
        d_scale = np.array([1, 10, 10], np.float32)
        level_scale = np.array([5, 50, 50], np.float32)
        indices = np.arange(len(values))
        windows = cpu_windows(values, indices, d_scale, fill, level_scale, 2)
        np.testing.assert_allclose(windows[:, :, :4], build_hybrid_inputs(values, d_scale, fill, indices, 2))
        np.testing.assert_allclose(windows[:, 0, 4, -1], [0, 0.4, 0.6])
        np.testing.assert_array_equal(windows[:, 0, 3, -1], [0, 1, 1])
        changed_future = values.copy()
        changed_future[-1] = 100
        np.testing.assert_array_equal(
            windows[:2], cpu_windows(changed_future, indices[:2], d_scale, fill, level_scale, 2),
        )

    def test_one_cpu_target_optimizes_all_three_components(self):
        torch.manual_seed(42)
        model = EndToEndHybridV2(
            DeltaOutputCode(["cpu_temp_c"], [[0.1, 0.2]]),
            n_input_metrics=3, level_context=True,
        )
        spikes, prediction, logits, _ = model.forward_seq(torch.rand(2, 1, 3, 5, 16))
        self.assertEqual(spikes.shape, (2, 1, 4))
        self.assertEqual(prediction.shape, (2, 1, 1))
        soft_pred = model.decoder(torch.sigmoid(logits))
        ((soft_pred - 0.5).square().mean() + logits.square().mean()).backward()
        self.assertGreater(torch.count_nonzero(model.host.conv1.weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(model.output_snn.weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(model.decoder.weight.grad).item(), 0)


if __name__ == "__main__":
    unittest.main()
