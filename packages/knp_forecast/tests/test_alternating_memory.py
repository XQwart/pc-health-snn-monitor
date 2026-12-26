import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from train_hybrid10 import train_population


class AlternatingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "knp_workdir").mkdir()
        (self.root / "knp_workdir/config.txt").write_text("")
        self.x = np.eye(2, 336, dtype=np.uint8)
        self.d = self.x[:, ::-1].copy()
        self.y = np.array([0, 1])

    def run_fit(self, alternate, expected):
        seen = []

        def helper(args):
            _, wd, weights, replay, output, spikes, *_ = args
            data = replay.read_text().splitlines()
            relays = np.zeros((20, 336), np.uint8)
            for i, line in enumerate(data):
                active, labels = line.split("|")
                relays[i, list(map(int, active.split()))] = 1
                teacher = np.array(list(map(int, labels.split())))
                if i % 10 == 9:
                    np.testing.assert_array_equal(
                        teacher, np.arange(20) // 10 == self.y[i // 10]
                    )
                else:
                    self.assertFalse(teacher.any())
            np.testing.assert_array_equal(
                relays, np.repeat(expected[len(seen)], 10, axis=0)
            )
            before = np.fromfile(weights, np.float32)
            if seen:
                np.testing.assert_array_equal(before, seen[-1])
            seen.append(before * 0.9)
            seen[-1].tofile(output)
            relays.tofile(wd / "spikes.mem.u8")
            np.ones((20, 20), np.uint8).tofile(spikes)

        folder = self.root / "global"
        with patch("train_hybrid10.run_helper", side_effect=helper):
            train_population(
                self.root, folder, 0, 5, self.x, self.y, 2, alternate_memory=alternate
            )
        return json.loads((folder / "training.json").read_text())["epochs"]

    def test_schedule_and_continuity(self):
        rows = self.run_fit(self.d, [self.x, self.d, self.x, self.d, self.x])
        self.assertEqual(
            [r["memory"] for r in rows],
            ["original", "dual", "original", "dual", "original"],
        )

    def test_default_is_unchanged(self):
        rows = self.run_fit(None, [self.x] * 5)
        self.assertTrue(all("memory" not in row for row in rows))

    def test_unaligned_rejected(self):
        with self.assertRaises(ValueError):
            self.run_fit(self.d[:-1], [])
