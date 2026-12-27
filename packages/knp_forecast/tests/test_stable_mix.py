import unittest

import numpy as np
from scale_mix import FINE, stable_pick


class StabilityTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(FINE, (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0))

    def test_worst_block_first(self):
        scores = np.zeros((7, 3))
        scores[0] = [0.7, 0.7, 0.1]
        scores[1] = [0.3, 0.3, 0.3]
        self.assertEqual(stable_pick(scores), 1)

    def test_mean_then_larger_alpha(self):
        scores = np.full((7, 3), 0.4)
        scores[0, 2] = 0.5
        self.assertEqual(stable_pick(scores), 0)
        scores[2] = scores[0]
        self.assertEqual(stable_pick(scores), 2)

    def test_invalid_blocks(self):
        for scores in [np.ones((7, 2)), np.full((7, 3), np.nan)]:
            with self.assertRaises(ValueError):
                stable_pick(scores)
