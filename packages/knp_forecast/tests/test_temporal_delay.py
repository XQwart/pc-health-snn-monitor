import unittest

import altai_hardware as ah
import numpy as np
from temporal_delay import COUNTS, WIDTH, delay_spec, delayed, initialize
from train_hybrid10 import initialize_width


class DelayTests(unittest.TestCase):
    def test_isolated_impulse(self):
        x = np.zeros((8, WIDTH), np.uint8)
        x[2, 17] = 1
        expected = np.zeros((8, 3 * WIDTH), np.uint8)
        expected[2, 17] = expected[3, WIDTH + 17] = expected[5, 2 * WIDTH + 17] = 1
        np.testing.assert_array_equal(delayed(x), expected)
        np.testing.assert_array_equal(
            ah.simulate_altai_network(delay_spec(), x)[0], expected
        )

    def test_prefix_independence(self):
        x = np.random.default_rng(42).integers(0, 2, (15, WIDTH), dtype=np.uint8)
        for end in (1, 2, 3, 7):
            np.testing.assert_array_equal(delayed(x[:end]), delayed(x)[:end])
        self.assertFalse(delayed(x[7:])[0, WIDTH:].any())

    def test_weights_and_sources(self):
        for seed, width in [
            (0, 50),
            (1, 50),
            (2, 50),
            (1000, 20),
            (2000, 20),
            (3000, 20),
        ]:
            weights, mask = initialize(seed, width)
            before, original = initialize_width(seed, width)
            banks = mask.reshape(3, WIDTH, width)
            np.testing.assert_array_equal(banks.sum(0), original)
            np.testing.assert_array_equal(
                banks.sum(1), np.tile(np.array(COUNTS)[:, None], (1, width))
            )
            np.testing.assert_array_equal(
                weights.reshape(3, WIDTH, width).sum(0), before
            )
            self.assertFalse(weights[~mask].any())
