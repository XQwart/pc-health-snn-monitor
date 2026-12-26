import tempfile
import unittest
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_multitick import present
from native_classifier import decode_ordinal
from onoff8 import activity, calibrate, difference, spec, votes
from train_hybrid10 import initialize_width, prepare
from train_onoff8 import teacher_bits


class OnOffTest(unittest.TestCase):
    def test_teacher(self):
        y = np.arange(5)
        targets = teacher_bits(y).reshape(5, 4, 2, 8)
        self.assertEqual(targets.dtype, np.bool_)
        np.testing.assert_array_equal(targets.sum(2), np.ones((5, 4, 8)))
        np.testing.assert_array_equal(targets[:, :, 1].sum((1, 2)), 8 * y)
        with self.assertRaises(ValueError):
            teacher_bits(np.array([5]))

    def test_teacher_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp)
            (wd / "knp_workdir").mkdir()
            (wd / "knp_workdir/config.txt").write_text("n_memory 336\n")
            y = np.arange(5)
            targets = teacher_bits(y)
            _, mask = initialize_width(0, 64)
            self.assertTrue((mask.sum(0) == 84).all())
            prepare(wd, wd, np.eye(5, 336), targets, mask)
            bits = np.array(
                [
                    list(map(int, s.split("|")[1].split()))
                    for s in (wd / "train.txt").read_text().splitlines()
                ]
            ).reshape(5, 10, 64)
            self.assertFalse(bits[:, :9].any())
            np.testing.assert_array_equal(bits[:, 9], targets)
            np.testing.assert_allclose(
                np.fromfile(wd / "head_d_h.f32", np.float32),
                -0.005 * targets.mean(0),
                rtol=1e-6,
            )

    def test_decoder(self):
        memory = np.zeros((17, 336), np.uint8)
        memory[:16, :4] = (np.arange(16)[:, None] >> np.arange(4)) & 1
        w = np.zeros((336, 64), np.int32)
        for j in range(4):
            w[j, 16 * j + 8 : 16 * j + 16] = 3
            w[4 + j, 16 * j : 16 * j + 8] = 3
        t = np.full(64, 7)
        for cuts in (np.ones(4, int), np.array([-3, 0, 3, 81])):
            g = spec(w, t, cuts)
            x = present(memory, g.n_inputs, 10)
            raw, _ = ah.simulate_altai_network(g, x)
            out = raw.reshape(-1, 11, 5)[:, 9]
            np.testing.assert_array_equal(out.sum(1), np.ones(len(memory)))
            expected = decode_ordinal(difference(votes(memory, w, t)) >= cuts)
            np.testing.assert_array_equal(out.argmax(1), expected)
            if (cuts == 1).all():
                np.testing.assert_array_equal(
                    expected, [i.bit_length() for i in range(16)] + [0]
                )

    def test_off_and_ties(self):
        counts = np.zeros((3, 4, 2), np.uint8)
        counts[1, 3] = [11, 1]
        counts[2, 3] = [5, 5]
        np.testing.assert_array_equal(difference(counts)[:, 3], [0, -10, 0])
        report = activity(counts, np.ones(4))
        self.assertEqual(report["silent_all"], 1)
        self.assertEqual(report["silent_pairs"], [3, 3, 3, 1])
        self.assertEqual(report["ties"], [3, 3, 3, 2])

    def test_calibration(self):
        y = np.tile(np.arange(5), 4)
        memory = teacher_bits(y).astype(np.uint8)
        w = np.eye(64, dtype=np.int32)
        t, _, cuts, _, counts = calibrate(memory, w, y)
        self.assertEqual(len(t), 64)
        np.testing.assert_array_equal(decode_ordinal(difference(counts) >= cuts), y)
