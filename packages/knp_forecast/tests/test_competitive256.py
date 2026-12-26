import unittest

import altai_hardware as ah
import numpy as np
from competitive256 import global_init, top_two
from evaluate_competitive256 import graph_spec, votes
from evaluate_multitick import present
from expansion256 import hidden_teacher
from train_hybrid10 import initialize_width


class CompetitionTests(unittest.TestCase):
    def test_reward(self):
        y = np.arange(5)
        eligible = hidden_teacher(y)
        x = np.ones((5, 1), np.uint8)
        w = np.arange(256)[None, :]
        result = top_two(x, w, eligible, 13, 1)
        expected = eligible & ((np.arange(256) % 16) >= 14)
        np.testing.assert_array_equal(result, expected)
        self.assertTrue((result.sum(1) == 16).all())
        self.assertFalse((result & ~eligible).any())

    def test_tied_scores(self):
        m = np.zeros((70, 5))
        w = np.zeros((5, 256))
        eligible = hidden_teacher(np.arange(70) % 5)
        first = top_two(m, w, eligible, 1, 1)
        np.testing.assert_array_equal(first, top_two(m, w, eligible, 1, 1))
        self.assertFalse(np.array_equal(first, top_two(m, w, eligible, 1, 2)))
        np.testing.assert_array_equal(
            first.reshape(-1, 16, 16).sum(2), eligible[:, ::16] * 2
        )

    def test_skip(self):
        for seed in range(3):
            w, m = global_init(seed)
            base, mask = initialize_width(seed, 50)
            np.testing.assert_array_equal(w[:336], base)
            np.testing.assert_array_equal(m[:336], mask)
            self.assertTrue((m[336:].sum(0) == 32).all())
            self.assertFalse(w[~m].any())

    def test_winner_and_reset(self):
        x = np.zeros((33, 592), np.uint8)
        x[:32, :5] = (np.arange(32)[:, None] >> np.arange(5)) & 1
        w = np.zeros((592, 50), np.int32)
        for i in range(5):
            w[i, 10 * i : 10 * i + 10] = 3
        t = np.full(50, 8)
        graph = graph_spec(w, t)
        raw, _ = ah.simulate_altai_network(graph, present(x, graph.n_inputs, 10))
        winners = raw.reshape(-1, 11, 5)[:, 9]
        self.assertTrue((winners.sum(1) == 1).all())
        np.testing.assert_array_equal(winners.argmax(1), votes(x, w, t).argmax(1))
        np.testing.assert_array_equal(winners.argmax(1), x[:, :5].argmax(1))
