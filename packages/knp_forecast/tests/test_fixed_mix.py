import unittest

import numpy as np
from fixed_mix import DIRECT, project


class FixedTests(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros((DIRECT + 5, 2), np.int32)
        self.w[:3] = [[2, 3], [-6, 9], [10, -15]]
        self.w[DIRECT:] = [[2, 3], [-6, 9], [10, -15], [-20, 30], [0, 0]]

    def test_endpoints(self):
        np.testing.assert_array_equal(project(self.w, 1), self.w)
        q = project(self.w, 0)
        self.assertFalse(q[DIRECT:].any())
        np.testing.assert_array_equal(q[:DIRECT], self.w[:DIRECT])

    def test_per_neuron_centers_and_ties(self):
        original = self.w.copy()
        q = project(self.w, 0.5)
        np.testing.assert_array_equal(
            q[DIRECT:], [[0, 0], [-2, 3], [6, -9], [-10, 15], [0, 0]]
        )
        np.testing.assert_array_equal(q[:DIRECT], original[:DIRECT])
        np.testing.assert_array_equal(self.w, original)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            project(self.w, 1.1)
        self.w[0, 0] = 4
        with self.assertRaises(ValueError):
            project(self.w, 0.75)
