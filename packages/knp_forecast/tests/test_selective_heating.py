import unittest

import numpy as np
from run_selective_heating import (
    CUTS,
    block_ids,
    confusion_grid,
    eligible,
    tune,
    verify_fixed,
)


class HeatingTests(unittest.TestCase):
    def test_histogram_matches_direct_decisions(self):
        rng = np.random.default_rng(42)
        n = 337
        y, off, on = rng.integers(0, 5, (3, n), dtype=np.int8)
        blocks = block_ids(n)
        self.assertEqual(np.bincount(blocks).tolist(), [85, 84, 84, 84])
        diff = rng.integers(-100, 101, n)
        diff[:2] = [-100, 100]
        grid = confusion_grid(y, blocks, off, on, diff)
        for cut, cm in zip(CUTS, grid):
            pred = np.where(diff >= cut, on, off)
            expected = np.zeros((4, 5, 5), int)
            np.add.at(expected, (blocks, y, pred), 1)
            np.testing.assert_array_equal(cm, expected)

    def test_strict_gain_and_alarm_limits(self):
        base = np.tile(np.eye(5, dtype=int) * 10, (4, 1, 1))
        base[:, 1, 0] = 10
        improved = base.copy()
        improved[:, 1, 1] += 10
        improved[:, 1, 0] = 0
        fp3 = improved.copy()
        fp3[0, 0, 3] = 1
        fp4 = improved.copy()
        fp4[0, 3, 4] = 1
        unstable = improved.copy()
        unstable[2:] = base[2:]
        unstable[2:, 0, 1] = 1
        np.testing.assert_array_equal(
            eligible(np.stack([base, improved, fp3, fp4, unstable]), base),
            [False, True, False, False, False],
        )

    def test_tied_score_preserves_parameters(self):
        x = np.zeros((40, 3), int)
        y = np.zeros(40, int)
        params = (
            np.ones((3, 50), int),
            np.ones(50, int),
            np.ones((3, 80), int),
            np.full(80, 10),
            np.ones(4, int),
            np.ones(5, int),
        )
        new, log = tune(x, y, params)
        self.assertEqual(log["after"], log["before"])
        verify_fixed(params, new)
        new[3][20] += 1
        with self.assertRaises(AssertionError):
            verify_fixed(params, new)
