import unittest

import numpy as np
from fixed_mix import DIRECT
from pair_mix import PAIRS, choose, combine


class PairTests(unittest.TestCase):
    def test_class_boundary(self):
        low = np.zeros((DIRECT + 2, 50), np.int32)
        low[:DIRECT] = 5
        high = low.copy()
        low[DIRECT:] = -2
        high[DIRECT:] = 3
        w = combine(low, high)
        np.testing.assert_array_equal(w[:DIRECT], low[:DIRECT])
        self.assertTrue(np.all(w[DIRECT:, :30] == -2))
        self.assertTrue(np.all(w[DIRECT:, 30:] == 3))
        high[0, 0] = 6
        with self.assertRaises(ValueError):
            combine(low, high)

    def test_maximin_and_diagonal(self):
        self.assertEqual(len(set(PAIRS)), 25)
        scores = np.zeros((25, 3))
        scores[0] = [0.8, 0.8, 0.2]
        scores[1] = [0.4, 0.4, 0.4]
        scores[6] = [0.3, 0.3, 0.3]
        self.assertEqual(choose(scores), 1)
        self.assertEqual(choose(scores, True), 6)
        scores[2] = [0.4, 0.5, 0.5]
        self.assertEqual(choose(scores), 2)

    def test_ties_and_nonfinite(self):
        scores = np.ones((25, 3))
        self.assertEqual(PAIRS[choose(scores)], (1.0, 1.0))
        scores[0, 2] = np.nan
        with self.assertRaises(ValueError):
            choose(scores)
