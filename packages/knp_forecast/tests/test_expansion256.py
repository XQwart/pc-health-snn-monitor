import unittest

import altai_hardware as ah
import numpy as np
from evaluate_multitick import make_spec, present
from expansion256 import hidden_teacher, initialize_head, initialize_hidden
from hidden256 import build, diversity
from train_hybrid10 import initialize_width
from tree10 import decode, margins, tree_spec


class ExpansionTest(unittest.TestCase):
    def test_teacher(self):
        y = np.arange(5)
        bits = hidden_teacher(y).reshape(5, 4, 2, 32)
        np.testing.assert_array_equal(bits.sum(2), np.ones((5, 4, 32)))
        np.testing.assert_array_equal(bits[:, :, 1].sum((1, 2)), y * 32)

    def test_reuse_initialization(self):
        for s in [0, 1, 2, 1000, 2000, 3000]:
            w, m = initialize_head(s)
            base, mask = initialize_width(s, 20)
            np.testing.assert_array_equal(w[:336], base)
            np.testing.assert_array_equal(m[:336], mask)
            self.assertTrue((m[336:].sum(0) == 32).all())
            self.assertFalse(w[~m].any())
        _, m = initialize_hidden(0)
        self.assertEqual(m.shape, (336, 256))
        self.assertTrue((m.sum(0) == 42).all())

    def test_hidden_and_decoding(self):
        rng = np.random.default_rng(3)
        m = rng.integers(0, 2, (31, 336), dtype=np.uint8)
        w = np.sign(initialize_hidden(3)[0]).astype(int)
        graph, cuts = build(m, w)
        h, _ = ah.simulate_altai_network(graph, m)
        np.testing.assert_array_equal(h, m @ w >= cuts)
        features = np.column_stack([m, h])
        readout = np.column_stack(
            [np.sign(initialize_head(s)[0]) for s in range(4)]
        ).astype(int)
        t = rng.integers(1, 45, 80)
        gates = np.array([1, 2, -4, 9])
        with self.assertRaises(ValueError):
            make_spec(readout, t, 10)
        model = tree_spec(readout, t, gates, partitioned=True)
        x = present(features, model.n_inputs, 10)
        out, _ = ah.simulate_altai_network(model, x)
        winners = out.reshape(-1, 11, 5)[:, 9]
        self.assertTrue((winners.sum(1) == 1).all())
        np.testing.assert_array_equal(
            winners.argmax(1), decode(margins(features, readout, t) >= gates)
        )

    def test_silent(self):
        info = diversity(np.zeros((6, 256), np.uint8))
        self.assertEqual(info["never_fired"], 256)
        self.assertEqual(info["effective_dimension"], 0)
        self.assertEqual(info["unique_traces"], 1)
