import unittest

import numpy as np
from evaluate_multitick import spike_counts
from hybrid10 import TICKS
from run_selective_low import threshold_table
from temporal_combined import GRID, MODELS, balanced_table


class CombinedHeatingTest(unittest.TestCase):
    def setUp(self):
        self.weights = np.full((2, 10), 12, dtype=int)
        self.currents = np.arange(80).reshape(8, 10)

    def test_normal_grid_unchanged(self):
        a = threshold_table(self.currents, self.weights, 42)
        b = balanced_table(self.currents, self.weights, 42)
        self.assertEqual(len(a), len(b))
        for (t, v), (other, z) in zip(a, b):
            self.assertEqual(t, other)
            np.testing.assert_array_equal(v, z)

    def test_partitioned_incumbent(self):
        with self.assertRaises(ValueError):
            threshold_table(self.currents, self.weights, 2225)
        table = balanced_table(self.currents, self.weights, 2225)
        self.assertEqual(table[0][0], 2225)
        self.assertTrue(all(1 <= t <= 2112 for t, _ in table[1:]))
        self.assertEqual(
            [t for t, _ in table], sorted({t for t, _ in table}, reverse=True)
        )
        for t, v in table:
            np.testing.assert_array_equal(
                v, spike_counts(self.currents, t, TICKS).sum(1)
            )

    def test_complete_grid(self):
        self.assertEqual(len(set(MODELS)) * len(set(GRID)), 126)
