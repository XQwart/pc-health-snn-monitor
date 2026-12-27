import unittest

import numpy as np
from soft10 import scores
from temporal_combined import predict
from temporal_strong_gain import LEVELS, pick, tune


class StrongGainTests(unittest.TestCase):
    def test_ties(self):
        values = np.zeros(len(LEVELS))
        self.assertEqual(pick(values, 8), 8)
        values[[1, 6, 10]] = 1
        self.assertEqual(pick(values, 8), 6)
        self.assertEqual(pick(values, 11), 10)
        values[0] = 2
        self.assertEqual(pick(values, 8), 0)
        values[0] = np.nan
        with self.assertRaises(ValueError):
            pick(values, 8)

    def test_strong_effect(self):
        bits = np.array([[True, False, True, True], [True, True, True, True]])
        votes = np.zeros((2, 5))
        off = scores(votes, bits, [1, 4, 0, 2, 2])
        np.testing.assert_array_equal(off[0], off[1])
        np.testing.assert_array_equal(
            scores(votes, bits, [1, 4, 3, 2, 2]) - off,
            [[0, 3, 3, -3, -3], [0, -3, -3, 3, 3]],
        )

    def test_only_gain_changes(self):
        x = np.ones((10, 2), dtype=int)
        y = np.ones(10, dtype=int)
        params = (
            np.zeros((2, 50), int),
            np.ones(50, int),
            np.zeros((2, 80), int),
            np.ones(80, int),
            np.array([0, 0, 1, 1]),
            np.array([1, 4, 8, 2, 2]),
        )
        chosen, m = tune(x, y, params)
        self.assertEqual(m["before"], 8)
        self.assertEqual(m["after"], 0)
        np.testing.assert_array_equal(chosen[-1], [1, 4, 0, 2, 2])
        np.testing.assert_array_equal(params[-1], [1, 4, 8, 2, 2])
        for a, b in zip(chosen[:-1], params[:-1]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(predict(x, chosen), y)
