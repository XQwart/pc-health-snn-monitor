import unittest
from pathlib import Path

import altai_hardware as ah
import numpy as np
from dual_memory import SLOW, dual


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(__file__).resolve().parents[3] / "runs/hybrid10_full/f60/memory.npz"
        cls.original = ah.load_altai_spec(base)
        cls.network = dual(cls.original)

    def test_fixed_budget(self):
        old = self.original.projections[0]
        new = self.network.projections[0]
        np.testing.assert_array_equal(new.post, old.post)
        np.testing.assert_array_equal(new.pre, old.pre)
        self.assertEqual(int(SLOW.sum()), 168)
        self.assertEqual(len(new.pre), 1608)
        np.testing.assert_array_equal(
            self.original.populations[0].activation_threshold, 1
        )
        with self.assertRaises(ValueError):
            dual(self.network)

    def test_three_small_changes(self):
        proj = self.original.projections[0]
        for j in (0, 2):
            x = np.zeros((4, self.original.n_inputs), np.uint8)
            line = proj.pre[(proj.post == j) & (proj.weight == 1)][0]
            x[:3, line] = 1
            base = ah.simulate_altai_network(self.original, x)[0]
            new = ah.simulate_altai_network(self.network, x)[0]
            np.testing.assert_array_equal(new[:, j], [0, 0, 1, 0])
            self.assertFalse(base[:, j].any())

    def test_unchanged_fast_channels(self):
        x = np.random.default_rng(42).integers(
            0, 2, (60, self.original.n_inputs), dtype=np.uint8
        )
        before = ah.simulate_altai_network(self.original, x)[0]
        after = ah.simulate_altai_network(self.network, x)[0]
        np.testing.assert_array_equal(before[:, ~SLOW], after[:, ~SLOW])
        self.assertTrue(np.any(before[:, SLOW] != after[:, SLOW]))
