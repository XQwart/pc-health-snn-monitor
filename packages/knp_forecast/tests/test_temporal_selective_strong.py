import unittest

import numpy as np
from run_selective_heating import tune
from temporal_combined import predict
from temporal_selective_strong import INDEX, verify


class SelectiveStrongTests(unittest.TestCase):
    def setUp(self):
        self.x = np.tile([[1, 0], [1, 1]], (16, 1))
        self.y = np.tile([1, 3], 16)
        b = np.zeros((2, 80), dtype=int)
        b[0, 20:30] = 1
        b[1, 30:40] = 5
        u = np.ones(80, dtype=int)
        u[20:40] = 5
        self.params = (
            np.zeros((2, 50), dtype=int),
            np.ones(50, dtype=int),
            b,
            u,
            np.array([0, 101, 1, 1]),
            (1, 2, 2, 1, 1),
        )

    def test_strong_only(self):
        selected, info = tune(self.x, self.y, self.params, node=INDEX)
        verify(self.params, selected)
        self.assertEqual(info["before"], [5, 5, 101])
        self.assertGreater(info["admissible"], 0)
        np.testing.assert_array_equal(predict(self.x, selected), self.y)
        self.assertEqual(self.params[4][1], 101)

    def test_guard_heating_and_other_specialists(self):
        for i, j in [(0, 0), (1, 0), (2, 0), (3, 0), (3, 40), (4, 0), (4, 2), (5, 1)]:
            selected = [np.array(p) for p in self.params]
            selected[i].flat[j] += 1
            with self.assertRaises(AssertionError):
                verify(self.params, selected)

    def test_no_gain(self):
        selected, info = tune(self.x, np.ones(32, dtype=int), self.params, node=INDEX)
        self.assertEqual(info["before"], info["after"])
        verify(self.params, selected)
