import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("sklearn"):
    from signal_probe import collisions, gate, groups, lag, metrics


@unittest.skipUnless(find_spec("sklearn"), "diagnostic readouts require scikit-learn")
class SignalTests(unittest.TestCase):
    def test_past_only(self):
        x = np.arange(1, 6)[:, None]
        np.testing.assert_array_equal(lag(x, 2).ravel(), [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(lag(x[:1], 2), [[0]])

    def test_gate_counts_only_silent_negatives_and_respects_ties(self):
        scores = np.zeros(1000)
        scores[:5] = [9, 8, 7, 6, 6]
        y = np.arange(1000) == 0
        mask = np.arange(1000) != 1
        self.assertEqual(gate(scores, y, mask), 6)
        self.assertEqual(sum(mask & ~y & (scores > 6)), 1)
        self.assertEqual(gate(scores[:100], y[:100], mask[:100]), 7)

    def test_exact_collisions(self):
        x = np.array([[0, 1], [0, 1], [1, 1], [0, 1], [1, 0]])
        y = np.array([True, False, True, False, False])
        np.testing.assert_array_equal(collisions(x, y), [2, 0])

    def test_silence_is_not_class_zero(self):
        data = {"votes": np.array([[1, 0], [0, 0], [1, 1]])}
        np.testing.assert_array_equal(groups(data)["silent"], [False, True, False])
        self.assertIsNone(metrics(np.zeros(4, bool), np.zeros(4)))
        self.assertEqual(
            metrics(np.array([True, False]), np.zeros(2)), {"auc": 0.5, "ap": 0.5}
        )
