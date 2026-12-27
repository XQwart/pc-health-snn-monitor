import tempfile
import unittest
from pathlib import Path

import numpy as np
from native_classifier import DEFAULT_BACKEND, DEFAULT_NATIVE_RUNNER
from train_gain_mix import MEM, train_teacher


class GainTests(unittest.TestCase):
    def run_example(self, path, setting):
        x = np.tile(np.array([[1, 0, 1, 0], [0, 1, 0, 1]], np.uint8), (20, 1))
        train_teacher(
            MEM / "f40/ordinal",
            path,
            0,
            1,
            x,
            x[:, :2].astype(bool),
            init=(np.zeros((4, 2), np.float32), np.ones((4, 2), bool)),
            direct_range=setting,
        )
        return np.load(path / "epoch1.npz")["weights"]

    def test_invalid_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, setting in enumerate([(2, 0), (2, 1.1), (4, 0.75), (-1, 0.75)]):
                with self.assertRaises(ValueError):
                    self.run_example(Path(tmp) / str(i), setting)

    @unittest.skipUnless(
        DEFAULT_BACKEND.is_file() and DEFAULT_NATIVE_RUNNER.is_file(),
        "native KNP required",
    )
    def test_native_update_from_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            normal, same, limited = [
                self.run_example(Path(tmp) / str(i), setting)
                for i, setting in enumerate([None, (2, 1.0), (2, 0.75)])
            ]
            np.testing.assert_array_equal(normal, same)
            np.testing.assert_array_equal(normal[:2], normal[2:])
            np.testing.assert_array_equal(normal[:2], limited[:2])
            self.assertTrue(np.all(normal[2:] != limited[2:]))
            self.assertFalse(np.allclose(limited[2:], 0.75 * normal[2:]))
