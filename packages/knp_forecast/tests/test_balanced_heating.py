import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from balanced_heating import schedule
from run_balanced_heating import average_precision, verify_fixed
from train_hybrid10 import train_teacher


class BalancedHeatingTests(unittest.TestCase):
    def test_schedule(self):
        for size in (20, 21):
            y = np.zeros(size, dtype=int)
            y[[0, 3, 5]] = [1, 2, 4]
            plan = schedule(y)
            np.testing.assert_array_equal(plan, schedule(y))
            self.assertEqual(plan.shape, (5, size))
            self.assertTrue(np.all(np.diff(plan) >= 0))
            np.testing.assert_array_equal(np.unique(plan), np.arange(size))
            np.testing.assert_array_equal((y[plan] > 0).sum(axis=1), size // 2)
            counts = np.bincount(plan.ravel())
            for mask in (y > 0, y == 0):
                self.assertLessEqual(np.ptp(counts[mask]), 1)

    def test_needs_both_binary_classes(self):
        for labels in ([0], [1, 2, 4], [-1, 0, 1]):
            with self.assertRaises(ValueError):
                schedule(np.array(labels))

    def test_precision_includes_ties(self):
        y = np.array([1, 0, 2, 0])
        score = np.array([3, 3, 1, -1])
        for order in ([0, 1, 2, 3], [1, 0, 2, 3]):
            self.assertAlmostEqual(
                average_precision(y[order], score[order]), (1 / 2 + 2 / 3) / 2
            )
        self.assertEqual(average_precision(y, y > 0), 1)
        self.assertEqual(average_precision(y * 0, score), 0)

    def test_only_heating_weights_can_change(self):
        original = [np.zeros((2, 40)) for _ in range(6)]
        changed = [a.copy() for a in original]
        changed[2][:, :20] += 1
        verify_fixed(original, changed)
        for i in range(len(original)):
            changed[i][0, 20] += 1
            with self.assertRaises(AssertionError):
                verify_fixed(original, changed)
            changed[i][0, 20] -= 1

    def test_joint_replay_and_rates(self):
        x = np.eye(4, 336, dtype=np.uint8)
        teacher = np.array([0, 1, 0, 0])[:, None] == np.arange(20) // 10
        plan = np.array([[0, 1, 1, 2], [1, 1, 2, 3]])
        seen = []

        def helper(args):
            _, wd, weights, replay, output, spikes, *_ = args
            idx = plan[len(seen)]
            lines = replay.read_text().splitlines()
            self.assertEqual(len(lines), 40)
            for i, line in enumerate(lines):
                active, target = line.split("|")
                self.assertEqual(int(active), idx[i // 10])
                bits = np.array(list(map(int, target.split())))
                np.testing.assert_array_equal(
                    bits, teacher[idx[i // 10]] & (i % 10 == 9)
                )
            np.testing.assert_allclose(
                np.fromfile(wd / "head_d_h.f32", np.float32), -0.0025
            )
            before = np.fromfile(weights, np.float32)
            if seen:
                np.testing.assert_array_equal(before, seen[-1])
            seen.append(before * 0.9)
            seen[-1].tofile(output)
            np.repeat(x[idx], 10, axis=0).tofile(wd / "spikes.mem.u8")
            np.ones((40, 20), np.uint8).tofile(spikes)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("train_hybrid10.run_helper", side_effect=helper),
        ):
            root = Path(tmp)
            (root / "knp_workdir").mkdir()
            (root / "knp_workdir/config.txt").write_text("")
            dest = root / "head"
            for bad in [plan[:1], plan + 1, plan - 2, plan.astype(float)]:
                with self.assertRaises(ValueError):
                    train_teacher(root, dest, 0, 2, x, teacher, epoch_indices=bad)
            train_teacher(root, dest, 0, 2, x, teacher, epoch_indices=plan)
            log = json.loads((dest / "training.json").read_text())
            self.assertEqual(log["source_positive_counts"], [3] * 10 + [1] * 10)
            self.assertEqual(len(seen), 2)
            for row in log["epochs"]:
                self.assertEqual(row["positive_counts"], [2] * 20)
                self.assertEqual(row["unique_windows"], 3)
