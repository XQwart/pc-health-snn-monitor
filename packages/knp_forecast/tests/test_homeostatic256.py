import unittest

import numpy as np
from competitive256 import top_two
from expansion256 import hidden_teacher
from homeostatic256 import balanced_top_two


class HomeostasisTests(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((64, 1), np.uint8)
        self.w = np.tile(np.arange(16, dtype=np.float32), (1, 16))
        self.mask = hidden_teacher(np.arange(64) % 5)

    def test_zero_gain(self):
        result = balanced_top_two(self.x, self.w, self.mask, 10, 3, gain=0)
        np.testing.assert_array_equal(result, top_two(self.x, self.w, self.mask, 10, 3))

    def test_budget_and_causality(self):
        a = balanced_top_two(self.x, self.w, self.mask, 2, 1)
        self.assertFalse((a & ~self.mask).any())
        np.testing.assert_array_equal(
            a.reshape(-1, 16, 16).sum(2), self.mask[:, ::16] * 2
        )
        np.testing.assert_array_equal(
            a[:33], balanced_top_two(self.x[:33], self.w, self.mask[:33], 2, 1)
        )
        np.testing.assert_array_equal(a[0], top_two(self.x, self.w, self.mask, 2, 1)[0])

    def test_repeated_leaders(self):
        mask = np.ones_like(self.mask)
        a = balanced_top_two(self.x, self.w, mask, 2, 1)
        self.assertLess(a.sum(0).max(), len(a))
        self.assertGreater(np.count_nonzero(a.sum(0)), 32)

    def test_skip_ineligible_windows(self):
        mask = np.ones_like(self.mask)
        mask[1::2, :16] = False
        a = balanced_top_two(self.x, self.w, mask, 2, 1)
        b = balanced_top_two(self.x[::2], self.w, mask[::2], 2, 1)
        # Break ties deterministically by avoiding equal penalized scores.
        np.testing.assert_array_equal(a[::2, :16], b[:, :16])

    def test_invalid_mask(self):
        self.mask[0, 0] = False
        with self.assertRaises(ValueError):
            balanced_top_two(self.x, self.w, self.mask, 3, 1)
