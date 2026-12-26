import unittest

import numpy as np
from evaluate_hybrid10 import summary
from run_selective_low import LOW, metrics, threshold_table, tune


class LowCalibrationTests(unittest.TestCase):
    def test_metrics_and_missing_classes(self):
        y = np.array([0, 2, 2, 4], np.int8)
        pred = np.array([1, 4, 3, 4])
        ref = summary(pred, y)
        f1, fp = metrics(pred, y)
        np.testing.assert_allclose(f1, ref["class_f1"])
        np.testing.assert_array_equal(fp, [ref["3"]["fp"], ref["4"]["fp"]])

    def test_grid_includes_original_and_respects_budget(self):
        x = np.arange(1000).reshape(100, 10)
        w = np.ones((5, 10), int)
        grid = threshold_table(x, w, 82)
        self.assertEqual(grid[0][0], 82)
        self.assertTrue(all(1 <= t <= 176 for t, _ in grid))
        self.assertLessEqual(len(grid), 33)

    def test_ties_retain_original(self):
        x = np.zeros((20, 4), int)
        y = np.arange(20) % 5
        params = (
            np.ones((4, 50), int),
            np.ones(50, int),
            np.ones((4, 80), int),
            np.full(80, 10),
            np.ones(4, int),
            [1] * 5,
        )
        new, info = tune(x, y, params)
        self.assertEqual(info["changed"], 0)
        np.testing.assert_array_equal(new[3], params[3])

    def test_only_low_changes_and_constraints_hold(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, (200, 10))
        y = rng.integers(0, 5, len(x))
        params = (
            rng.integers(-4, 5, (10, 50)),
            np.full(50, 20),
            rng.integers(-4, 5, (10, 80)),
            np.full(80, 30),
            np.ones(4, int),
            [1, 2, 4, 4, 4],
        )
        new, info = tune(x, y, params)
        keep = np.ones(80, bool)
        keep[LOW] = False
        np.testing.assert_array_equal(new[3][keep], params[3][keep])
        a, b = info["base"], info["selected"]
        self.assertGreaterEqual(b["macro_f1"], a["macro_f1"])
        for k in (0, 3, 4):
            self.assertGreaterEqual(b["class_f1"][k], a["class_f1"][k])
        for k in ("3", "4"):
            self.assertLessEqual(b[k]["fp"], a[k]["fp"])
