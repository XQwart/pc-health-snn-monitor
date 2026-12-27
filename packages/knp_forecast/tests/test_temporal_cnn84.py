import unittest
from types import SimpleNamespace

import numpy as np
import torch
from hybrid_model import HybridAltAINetV2
from output_code import DeltaOutputCode
from temporal_cnn84 import N_METRICS, WINDOW, CNNClassifier, dataset, epoch_indices


class CNN84Tests(unittest.TestCase):
    def test_same_host_as_regression_and_trainable_from_class_logits(self):
        torch.manual_seed(42)
        model = CNNClassifier().eval()
        names = [str(i) for i in range(N_METRICS)]
        host = HybridAltAINetV2(DeltaOutputCode(names, [[1.0]] * N_METRICS)).eval()
        host.load_state_dict(model.encoder.state_dict())
        x = torch.randn(4, N_METRICS, 4, WINDOW)
        logits = model(x)
        self.assertEqual(logits.shape, (4, 5))
        torch.testing.assert_close(
            logits, model.head(host.encode_host_raw(x).flatten(1))
        )
        torch.nn.functional.cross_entropy(logits, torch.arange(4)).backward()
        for layer in (model.encoder.conv1, model.encoder.conv3, model.head):
            self.assertGreater(torch.count_nonzero(layer.weight.grad).item(), 0)

    def test_split_reset_alignment_and_causality(self):
        names = [f"p{i}_core{j}_temp" for i in range(2) for j in range(16)]
        names += [f"other_{i}" for i in range(N_METRICS - 32)]
        raw = SimpleNamespace(values=np.zeros((8, N_METRICS)), metrics=names)
        raw.values[2:7, :32] = np.array([40, 40.5, 42, 45, 51])[:, None]
        args = (raw, (2, 7), np.ones(N_METRICS), np.zeros(N_METRICS))
        x, y = dataset(*args)
        self.assertEqual(x.shape, (4, N_METRICS, 4, WINDOW))
        self.assertEqual(y.tolist(), [1, 2, 3, 4])
        self.assertEqual(x[0, 0, 3].sum().item(), 1)
        raw.values[:2] = 100
        raw.values[6:] = 0
        changed_x, changed_y = dataset(*args)
        torch.testing.assert_close(x, changed_x)
        self.assertEqual(changed_y.tolist(), [1, 2, 3, 0])

    def test_majority_rotation_covers_fit_twice(self):
        y = torch.tensor([0] * 19 + [1, 2, 3, 4])
        batches = list(epoch_indices(y))
        self.assertEqual(len(batches), 8)
        for ids in batches:
            self.assertEqual(len(ids.unique()), len(ids))
            self.assertEqual(sorted(y[ids][y[ids] > 0].tolist()), [1, 2, 3, 4])
        self.assertEqual(
            torch.bincount(torch.cat(batches)).tolist(), [2] * 19 + [8] * 4
        )


if __name__ == "__main__":
    unittest.main()
