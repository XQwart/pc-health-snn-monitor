import unittest

import altai_hardware as ah
import numpy as np
from evaluate_multitick import present, spike_counts
from soft10 import scores, select, soft_spec
from tree10 import margins


class SoftTests(unittest.TestCase):
    def test_overrule_and_ties(self):
        votes = np.zeros((2, 5), int)
        votes[0, 4] = 20
        votes[1, 1] = 0
        bits = np.zeros((2, 4), bool)
        self.assertEqual(scores(votes, bits, (1, 1, 1, 1, 1))[0].argmax(), 4)
        tied = scores(votes, bits, (1, 1, 1, 1, 1))[1]
        self.assertEqual(tied[0], tied[1])
        self.assertEqual(
            scores(np.zeros((1, 5)), bits[:1], (1, 1, 1, 1, 1)).argmax(), 0
        )

    def test_delayed_votes(self):
        rng = np.random.default_rng(45)
        memory = np.zeros((41, 336), np.uint8)
        memory[:40, :12] = rng.integers(0, 2, (40, 12))
        w = np.zeros((336, 130), np.int32)
        w[:12] = rng.choice([-3, -1, 1, 3], (12, 130))
        t = rng.integers(1, 45, 130)
        cuts = np.array([1, -3, 1, 9])
        votes = spike_counts(memory @ w[:, :50], t[:50], 10).reshape(-1, 5, 10).sum(2)
        bits = margins(memory, w[:, 50:], t[50:]) >= cuts
        for gains in [(1, 8, 8, 8, 8), (2, 16, 1, 4, 4), (4, 1, 16, 2, 2)]:
            graph = soft_spec(w, t, cuts, gains)
            output, _ = ah.simulate_altai_network(
                graph, present(memory, graph.n_inputs, 10)
            )
            final = output.reshape(-1, 11, 5)[:, 9]
            np.testing.assert_array_equal(final.sum(1), np.ones(len(memory)))
            np.testing.assert_array_equal(
                final.argmax(1), scores(votes, bits, gains).argmax(1)
            )

    def test_selection(self):
        votes = np.eye(5, dtype=int) * 100
        gains, values = select(votes, np.zeros((5, 4), bool), np.arange(5))
        self.assertEqual(len(values), 375)
        self.assertEqual(max(values), 1)
        self.assertEqual(gains, (1, 1, 1, 1, 1))
