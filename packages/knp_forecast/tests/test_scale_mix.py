import unittest

import numpy as np
from export_native_altai import quantize_head_weights
from scale_mix import ALPHAS, pick, quantize


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((600, 3), bool)
        self.mask[:100] = True
        self.mask[592:] = True
        self.weights = (
            np.random.default_rng(42).uniform(-1, 1, self.mask.shape).astype(np.float32)
            * self.mask
        )

    def test_off_removes_direct_from_codebook(self):
        w = quantize(self.weights, self.mask, 0.0)
        ref, _ = quantize_head_weights(self.weights[:592], head_mask=self.mask[:592])
        np.testing.assert_array_equal(w[:592], ref)
        self.assertFalse(w[592:].any())

    def test_joint_requantization_preserves_input(self):
        saved = self.weights.copy()
        for a in ALPHAS[1:]:
            w = quantize(self.weights, self.mask, a)
            ref = saved.copy()
            ref[592:] *= a
            expected, _ = quantize_head_weights(ref, head_mask=self.mask)
            np.testing.assert_array_equal(w, expected)
            self.assertTrue(np.all(w[592:] != 0))
            for col in w.T:
                self.assertLessEqual(len(np.unique(abs(col[col != 0]))), 4)
        np.testing.assert_array_equal(saved, self.weights)
        self.assertTrue(self.mask[592:].all())

    def test_calibration_ties(self):
        self.assertEqual(pick([1, 1, 1, 1, 1]), 4)
        self.assertEqual(pick([0, 2, 1, 0, 1]), 1)
        with self.assertRaises(ValueError):
            quantize(self.weights, self.mask, -1)
