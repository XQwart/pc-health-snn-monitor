import unittest

import numpy as np
from evaluate_competitive256 import votes
from run_soft_joint import calibrate, macro
from soft10 import scores


class JointCalibrationTests(unittest.TestCase):
    def test_returned_parameters_reproduce_best_score(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, (80, 8))
        y = rng.integers(0, 5, len(x))
        w = rng.integers(-5, 6, (8, 50))
        t = np.full(50, 20)
        diff = rng.integers(-5, 6, (len(x), 4))
        cuts = np.ones(4, int)
        gains = [1, 2, 1, 2, 2]
        new_t, new_cuts, new_gains, history = calibrate(x, y, w, t, diff, cuts, gains)
        pred = scores(votes(x, w, new_t), diff >= new_cuts, new_gains).argmax(1)
        self.assertAlmostEqual(macro(pred, y), history[-1])
        self.assertTrue(np.all(np.diff(history) >= 0))
        self.assertTrue(np.all(new_t <= 176 * np.abs(w).max(0)))
        np.testing.assert_array_equal(new_t, np.repeat(new_t[::10], 10))
        np.testing.assert_array_equal(t, 20)
        np.testing.assert_array_equal(cuts, 1)

    def test_ties_preserve_settings(self):
        x = np.zeros((10, 2), int)
        w = np.ones((2, 50), int)
        t = np.full(50, 4)
        cuts = np.ones(4, int)
        gains = [1, 4, 1, 1, 1]
        nt, nc, ng, h = calibrate(
            x, np.zeros(10, int), w, t, np.zeros((10, 4), int), cuts, gains
        )
        np.testing.assert_array_equal(nt, t)
        np.testing.assert_array_equal(nc, cuts)
        self.assertEqual(ng, gains)
        self.assertEqual(h, [0.2, 0.2])
