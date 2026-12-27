import unittest

import numpy as np
from temporal_compare15 import diagnostic
from temporal_strong import ALL, GRID, replace_strong, sampling


class StrongTests(unittest.TestCase):
    def test_schedule(self):
        y = np.array([0] * 50 + [1] * 20 + [2] * 8 + [3] * 2 + [4])
        keep, binary, plan = sampling(y)
        np.testing.assert_array_equal(keep, y >= 1)
        np.testing.assert_array_equal(binary, y[keep] >= 3)
        self.assertEqual(plan.shape, (5, 31))
        np.testing.assert_array_equal(binary[plan].sum(1), 15)
        np.testing.assert_array_equal(sampling(y)[2], plan)
        np.testing.assert_array_equal(np.unique(plan), np.arange(31))

    def test_replace_only_strong(self):
        original = (1, 2, np.zeros((336, 80)), 3, 4, 5)
        new = replace_strong(original, np.ones((336, 20)))
        np.testing.assert_array_equal(original[2], 0)
        np.testing.assert_array_equal(new[2][:, :20], 0)
        np.testing.assert_array_equal(new[2][:, 20:40], 1)
        np.testing.assert_array_equal(new[2][:, 40:], 0)
        self.assertEqual(new[:2] + new[3:], original[:2] + original[3:])
        self.assertEqual(len(set(ALL)) * len(set(GRID)), 135)

    def test_conditional_diagnostics(self):
        y = np.arange(5)
        d = {
            "y": y,
            "old_bit": y >= 3,
            "new_bit": y <= 3,
            "combined": y,
            "strong": y.copy(),
        }
        self.assertEqual(
            diagnostic(d), {"bits": 4, "classes": 0, "tp": [2, 1], "fp": [0, 2]}
        )
        d["strong"][3] = 4
        with self.assertRaises(ValueError):
            diagnostic(d)
