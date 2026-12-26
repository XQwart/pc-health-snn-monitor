import unittest

import altai_hardware as ah
import numpy as np
from evaluate_competitive256 import votes
from evaluate_multitick import present
from expansion256 import initialize_head
from single_specialist import binary_cut, graph_spec, margin, route, tune


class SingleSpecialistTests(unittest.TestCase):
    def test_connections(self):
        for size in (20, 64):
            w, mask = initialize_head(5000, size)
            self.assertEqual(w.shape, (592, size))
            self.assertFalse(w[~mask].any())
            np.testing.assert_array_equal(mask[:336].sum(0), np.full(size, 84))
            np.testing.assert_array_equal(mask[336:].sum(0), np.full(size, 32))

    def test_block_cut_matches_direct_search(self):
        d = np.array([-320, 320, -10, 0, 0, 1, 5, 314, -39, -22, -22, 319])
        positive = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1], bool)
        block = np.repeat(np.arange(3), [2, 6, 4])
        score, cut, scores = binary_cut(d, positive, block, 320)

        def brute(c):
            pred = d >= c
            f = []
            for b in range(3):
                ok = block == b
                f.append(
                    sum(
                        ((pred == i) & (positive == i) & ok).sum()
                        / max(
                            1, ((pred == i) & ok).sum() + ((positive == i) & ok).sum()
                        )
                        for i in [True, False]
                    )
                )
            return f

        expected = max(range(-320, 322), key=lambda c: (np.mean(brute(c)), -abs(c - 1)))
        self.assertEqual(cut, expected)
        np.testing.assert_allclose(scores, brute(expected))
        self.assertAlmostEqual(score, np.mean(scores))

    def test_disabled_gate_rejects_even_maximum_vote(self):
        v = np.eye(5, dtype=int)
        d = np.array([320, -320, 320, -320, 320])
        y = np.arange(5)
        choice, _ = tune(v, d, 1, y, np.array_split(np.arange(5), 3), 32)
        self.assertIsNone(choice["width"])
        self.assertEqual(choice["gates"], [321, 321])
        np.testing.assert_array_equal(route(v, d, choice["gates"]), y)
        np.testing.assert_array_equal(route(v, d, [320, 320]), [0, 1, 3, 2, 4])

    def test_pooled_guard_even_if_mean_improves(self):
        y = np.array([3, 3, 3, 2, 2, 3, 2, 3, 2, 2, 3, 2])
        base = np.array([2, 3, 2, 3, 2, 2, 3, 2, 3, 3, 3, 2])
        d = np.array([1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1])
        choice, rows = tune(np.eye(5)[base], d, 1, y, np.split(np.arange(12), 3), 32)
        self.assertGreater(rows[-1]["mean"], rows[0]["mean"])
        self.assertLess(rows[-1]["pooled"], rows[0]["pooled"])
        self.assertIsNone(choice["width"])

    def test_graph_for_all_spike_periods(self):
        w = np.eye(114, dtype=np.int32)
        t = np.ones(114, dtype=np.int32)
        t[50:] = np.tile(np.arange(1, 17), 4)
        x = np.zeros((36, 114), dtype=np.uint8)
        x[:16, 20] = 1
        x[16:32, 30] = 1
        x[np.arange(16), 82 + np.arange(16)] = 1
        x[16 + np.arange(16), 50 + np.arange(16)] = 1
        x[32:, 50:] = 1
        x[32, 20:41:10] = 1
        x[33, 40] = 1
        x[34, 10] = 1
        v = votes(x, w[:, :50], t[:50])
        d = margin(x, w[:, 50:], t[50:])
        np.testing.assert_array_equal(d[:16], 10 // np.arange(1, 17))
        for gates in ([1, 1], [2, 2], [3, 3], [5, 5], [10, 10], [321, 321], [-4, 5]):
            graph = graph_spec(w, t, gates)
            raw, _ = ah.simulate_altai_network(graph, present(x, graph.n_inputs, 10))
            out = raw.reshape(-1, 11, 5)[:, 9]
            np.testing.assert_array_equal(out.sum(1), np.ones(len(x)))
            np.testing.assert_array_equal(out.argmax(1), route(v, d, gates))
        audit = ah.audit_altai_network(graph)
        self.assertEqual(audit["populations"]["flags"]["max_fanin_per_neuron"], 512)
