import unittest

import numpy as np
from encoder_skip import initialize
from mix_encoder_skip import audit, choose, select


class MixedTests(unittest.TestCase):
    def test_matched_weights_and_separate_pools(self):
        x = np.random.default_rng(42).integers(0, 2, (500, 180), dtype=np.uint8)
        x[:, 0] = 0
        x[:, 1] = 1
        x[:, 2] = x[:, 3]
        x[:, 4] = 1 - x[:, 3]
        labels = [f"m{j // 5}:level" for j in range(180)]
        y = np.arange(500) % 5
        lines, (w, mask), ids, pools = select(x, y, labels, 1)
        self.assertNotIn(0, lines)
        self.assertNotIn(1, lines)
        self.assertLessEqual(audit(x, labels, ids, pools)["max_abs"], 0.7)
        _, (before, old) = initialize(1, len(labels))
        np.testing.assert_array_equal(w.T[mask.T], before.T[old.T])
        np.testing.assert_array_equal(mask[:592], old[:592])
        self.assertFalse(w[~mask].any())
        for j, row in enumerate(ids):
            np.testing.assert_array_equal(lines[mask[592:, j]], np.sort(row))
            self.assertTrue(np.isin(row[:16], pools[j // 10]).all())
            self.assertFalse(np.isin(row[16:], pools[j // 10]).any())
        np.testing.assert_array_equal(select(x, y, labels, 1)[2], ids)

    def test_constraints_across_halves(self):
        corr = np.eye(36)
        corr[16, 0] = corr[0, 16] = -0.9
        corr[17, 1] = corr[1, 17] = 0.8
        names = list(range(36))
        names[1] = names[18] = names[0]
        ids = choose(
            np.arange(16), np.arange(36), names, corr, np.random.default_rng(1)
        )
        self.assertEqual(len(ids), 32)
        self.assertTrue(set(ids).isdisjoint({16, 17, 18}))

    def test_does_not_relax_limit(self):
        with self.assertRaises(ValueError):
            choose(
                np.arange(16),
                np.arange(40),
                list(range(40)),
                np.ones((40, 40)),
                np.random.default_rng(2),
            )
