import unittest

import numpy as np
from run_selective_heating import block_ids
from temporal_combined import predict
from temporal_joint_gain import PAIRS, choose, tune


class JointGainTests(unittest.TestCase):
    def setUp(self):
        self.base = np.tile(np.eye(5, dtype=int) * 20, (4, 1, 1))
        self.base[:, 1, 0] = 10
        self.cm = np.tile(self.base, (len(PAIRS), 1, 1, 1))

    def test_require_both_alarm_limits(self):
        self.cm[1:3, :, 1, 1] += 10
        self.cm[1:3, :, 1, 0] = 0
        self.cm[1, 0, 0, 3] = 1
        self.cm[1, 0, 0, 0] -= 1
        self.cm[2, 0, 3, 4] = 1
        self.cm[2, 0, 3, 3] -= 1
        best, valid = choose(self.cm, 0)
        self.assertEqual(best, 0)
        self.assertFalse(valid.any())

    def test_worst_block_first_then_distance(self):
        self.cm[1, :3, 1, 0] = 0
        self.cm[1, :3, 1, 1] += 10
        self.cm[2:4, :, 1, 0] -= 1
        self.cm[2:4, :, 1, 1] += 1
        best, valid = choose(self.cm, 0)
        self.assertEqual(valid.sum(), 3)
        self.assertEqual(best, 2)

    def test_grid_matches_direct_output(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, (83, 4))
        y = rng.integers(0, 5, len(x))
        params = (
            rng.integers(-2, 3, (4, 50)),
            np.full(50, 5),
            rng.integers(-2, 3, (4, 80)),
            np.full(80, 5),
            np.array([2, 4, 0, 1]),
            np.array([1, 4, 2, 2, 2]),
        )
        new, _, grid = tune(x, y, params)
        np.testing.assert_array_equal(params[-1], [1, 4, 2, 2, 2])
        np.testing.assert_array_equal(new[-1][[0, 3, 4]], [1, 2, 2])
        self.assertEqual(len(PAIRS), 289)
        for i, (h, s) in enumerate(PAIRS):
            pred = predict(x, (*params[:-1], [1, h, s, 2, 2]))
            expected = np.zeros((4, 5, 5), int)
            np.add.at(expected, (block_ids(len(y)), y, pred), 1)
            np.testing.assert_array_equal(expected, grid["confusion"][i])
