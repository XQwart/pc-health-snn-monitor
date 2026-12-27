import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_selected_skip import paired
from encoder_skip import initialize
from select_encoder_skip import information, select


class SelectedSkipTests(unittest.TestCase):
    def test_information_in_bits(self):
        y = np.repeat(np.arange(5), 20)
        spikes = np.column_stack(
            [y == 4, y != 4, np.zeros(len(y)), np.arange(len(y)) % 2]
        )
        scores, active = information(spikes, y)
        h = -0.2 * np.log2(0.2) - 0.8 * np.log2(0.8)
        np.testing.assert_allclose(scores[4], [h, h, 0, 0], atol=1e-14)
        np.testing.assert_array_equal(active, [20, 80, 0, 50])

    def test_mask_and_initial_weight_pairing(self):
        x = np.random.default_rng(42).integers(0, 2, (500, 130), dtype=np.uint8)
        y = np.arange(len(x)) % 5
        x[:, 0] = y == 4
        x[:, 1] = 0
        x[:9, 1] = 1
        lines, (w, mask), _, _, pools = select(x, y, 0)
        self.assertEqual(pools[4, 0], 0)
        self.assertNotIn(1, lines)
        _, (before, old) = initialize(0, 130)
        np.testing.assert_array_equal(w.T[mask.T], before.T[old.T])
        np.testing.assert_array_equal(mask[:592], old[:592])
        self.assertFalse(w[~mask].any())
        for j in range(50):
            used = lines[mask[592:, j]]
            self.assertEqual(len(np.unique(used)), 32)
            self.assertTrue(np.isin(used, pools[j // 10]).all())
        again = select(x, y, 0)
        np.testing.assert_array_equal(again[1][1], mask)
        np.testing.assert_array_equal(select(x, y, 1)[-1], pools)

    def test_paired_comparison_checks_time(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [0, 1]:
                path = root / str(i)
                path.mkdir()
                np.savez(path / "val_predictions.npz", timestamps=np.arange(4) + i)
            with self.assertRaises(AssertionError):
                paired(root / "0", root / "1", "val")
