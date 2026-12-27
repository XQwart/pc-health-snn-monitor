import unittest

import numpy as np
from compare_encoder_skip import compare
from competitive256 import global_init
from encoder_skip import encode, initialize
from telemetry_encoder import MetricCode, TelemetryEncoder


class EncoderSkipTests(unittest.TestCase):
    def test_sparse_extension_preserves_base(self):
        for seed in range(3):
            lines, (w, mask) = initialize(seed, 1289)
            base, old = global_init(seed)
            np.testing.assert_array_equal(w[:592], base)
            np.testing.assert_array_equal(mask[:592], old)
            np.testing.assert_array_equal(mask[592:].sum(0), np.full(50, 32))
            self.assertTrue(np.all(mask[592:].any(1)))
            self.assertTrue(np.all(np.diff(lines) > 0))
            self.assertFalse(w[~mask].any())
            self.assertEqual(len(lines) + 592, len(w))

    def test_direct_channel_order_and_reset(self):
        enc = TelemetryEncoder([MetricCode("a", (0.0, 1.0, 2.0), (0.5,))])
        values = np.array([[0.0], [1.0], [2.0]])
        full = encode(enc, slice(None), values, ("a",))
        lines = np.array([0, 2, 4])
        np.testing.assert_array_equal(
            encode(enc, lines, values, ("a",)), full[:, lines]
        )
        self.assertTrue(full[1, 3])
        self.assertFalse(full[0, 4])
        with self.assertRaises(ValueError):
            encode(enc, lines, values, ("b",))

    def test_recovered_and_lost_are_paired(self):
        v = np.eye(5, dtype=int)[[0, 1, 4, 0, 0]]
        v[[0, 3]] = 0
        new = np.eye(5, dtype=int)[[4, 4, 0, 4, 0]]
        base = v.argmax(1)
        result = compare(
            {
                "y": np.array([4, 4, 4, 1, 0]),
                "baseline_votes": v,
                "votes": new,
                "base": base,
                "skip": new.argmax(1),
                "off": base,
                "retuned": base,
            }
        )
        for key in ["recovered_silent", "recovered_active", "lost", "false_on_silent"]:
            self.assertEqual(result[key], 1)
