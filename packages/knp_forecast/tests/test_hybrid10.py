import unittest

import altai_hardware as ah
import numpy as np
from evaluate_hybrid10 import branches
from evaluate_multitick import present
from hybrid10 import GAINS, TICKS, class_support, fuse, hybrid_spec, reference
from train_hybrid10 import initialize


class TestHybrid(unittest.TestCase):
    def test_initialization(self):
        a, m = initialize(0)
        self.assertFalse(a[~m].any())
        self.assertTrue((m.sum(0) == 84).all())
        np.testing.assert_array_equal(initialize(0)[0], a)
        self.assertFalse(np.array_equal(initialize(1)[0], a))

    def test_ordinal_alone_and_ties(self):
        bits = np.arange(4) < np.arange(5)[:, None]
        np.testing.assert_array_equal(class_support(bits).argmax(1), np.arange(5))
        votes = np.zeros((5, 5), int)
        np.testing.assert_array_equal(fuse(votes, bits, (1, 1)), np.arange(5))
        votes[2, 1] = 1
        self.assertEqual(fuse(votes, bits, (1, 1))[2], 1)
        self.assertEqual(branches(votes, bits)["fallback"][2], 1)
        self.assertEqual(fuse(votes, bits, (1, 2))[2], 2)

    def test_delays_reset_and_all_bit_patterns(self):
        # Every raw four-bit pattern, including non-monotonic codes, then silence.
        rng = np.random.default_rng(12)
        mem = np.zeros((33, 336), dtype=np.uint8)
        mem[:32, :4] = (np.arange(32)[:, None] >> np.arange(4)) & 1
        mem[:32, 4:12] = rng.integers(0, 2, (32, 8))
        ordinal = np.eye(336, 4, dtype=np.int32)
        wta = np.zeros((336, 50), dtype=np.int32)
        wta[4:12] = rng.choice([-3, -1, 1, 3], (8, 50))
        params = (wta, np.arange(1, 51), ordinal, np.ones(4, dtype=int))
        votes, bits = reference(mem, *params)
        self.assertEqual(votes[-1].sum(), 0)
        for gain in GAINS:
            spec = hybrid_spec(*params, gain)
            x = present(mem, spec.n_inputs, TICKS)
            out, _ = ah.simulate_altai_network(spec, x)
            final = out.reshape(len(mem), TICKS + 1, 5)[:, TICKS - 1]
            self.assertTrue((final.sum(1) == 1).all())
            np.testing.assert_array_equal(final.argmax(1), fuse(votes, bits, gain))
