import unittest

import altai_hardware as ah
import numpy as np
from evaluate_multitick import present
from train_tree10 import targets
from tree10 import TICKS, binary_cut, decode, margins, tree_spec, tune_paths


class TreeTest(unittest.TestCase):
    def test_subsets(self):
        y = np.arange(5)
        for (keep, pos), ids, truth in zip(
            targets(y),
            [[0, 1, 2, 3, 4], [1, 2, 3, 4], [1, 2], [3, 4]],
            [[0, 1, 1, 1, 1], [0, 0, 1, 1], [0, 1], [0, 1]],
        ):
            np.testing.assert_array_equal(y[keep], ids)
            np.testing.assert_array_equal(pos[keep], truth)

    def test_all_paths(self):
        mem = np.zeros((17, 336), np.uint8)
        mem[:16, :4] = (np.arange(16)[:, None] >> np.arange(4)) & 1
        w = np.zeros((336, 80), np.int32)
        for j in range(4):
            w[j, 20 * j + 10 : 20 * j + 20] = 3
            w[4, 20 * j : 20 * j + 10] = 2
        t = np.full(80, 7)
        for cuts in [
            np.ones(4, int),
            np.array([0, 1, 10, -1]),
            np.array([1, 1, 101, -100]),
        ]:
            graph = tree_spec(w, t, cuts)
            raw, _ = ah.simulate_altai_network(
                graph, present(mem, graph.n_inputs, TICKS)
            )
            valid = raw.reshape(len(mem), 11, 5)[:, 9]
            self.assertTrue((valid.sum(1) == 1).all())
            pred = decode(margins(mem, w, t) >= cuts)
            np.testing.assert_array_equal(valid.argmax(1), pred)
            if (cuts == 1).all():
                np.testing.assert_array_equal(
                    pred, [0, 1, 0, 3, 0, 2, 0, 3, 0, 1, 0, 4, 0, 2, 0, 4, 0]
                )

    def test_cut(self):
        diff = np.array([-100, -1, 0, 100])
        self.assertEqual(binary_cut(diff, diff >= 0), (1.0, 0))
        self.assertEqual(binary_cut(diff, diff > 0), (1.0, 1))
        self.assertEqual(binary_cut(diff, diff > 99), (1.0, 1))

    def test_joint(self):
        y = np.arange(5)
        diff = np.stack([v.astype(int) for _, v in targets(y)], axis=1)
        cuts = tune_paths(diff, y, np.array([0, 1, 1, 1]))
        np.testing.assert_array_equal(decode(diff >= cuts), y)

    def test_signed_margin_reference(self):
        rng = np.random.default_rng(24)
        diff = rng.integers(-100, 101, size=411)
        positive = rng.random(len(diff)) < 0.15

        def score(c):
            pred = diff >= c
            return sum(
                ((pred == b) & (positive == b)).sum()
                / max(1, (pred == b).sum() + (positive == b).sum())
                for b in [True, False]
            )

        value, cut = binary_cut(diff, positive)
        self.assertAlmostEqual(value, score(cut))
        self.assertAlmostEqual(value, max(score(c) for c in range(-100, 102)))

    def test_sparse_binary(self):
        from train_hybrid10 import initialize

        w, mask = initialize(0, 2)
        self.assertEqual(w.shape, (336, 20))
        self.assertTrue((mask.sum(0) == 84).all())
        self.assertFalse(w[~mask].any())
