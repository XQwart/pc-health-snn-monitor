import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from compare_specialist_seeds import POOLED, TEST, VAL, aggregate, combinations, paired
from compare_tree10 import RUNS
from evaluate_specialist_seeds import Segment, splits
from run_single_specialist import fit_boundary
from run_specialist_seeds import SEEDS, WIDTHS, location


class SpecialistSeedTests(unittest.TestCase):
    def test_paired_grid(self):
        self.assertEqual(len(SEEDS), 10)
        self.assertTrue(set(SEEDS).isdisjoint({5000, 5001, 5002}))
        folders = {
            location(Path("out"), seed, r, w)
            for seed, r, w in product(SEEDS, RUNS, WIDTHS)
        }
        self.assertEqual(len(folders), 100)

    def test_training_seed_and_labels(self):
        x = np.eye(5, 592, dtype=np.uint8)
        y = np.arange(5)
        for width in WIDTHS:
            with (
                patch("run_single_specialist.features", return_value=(x, y)),
                patch("run_single_specialist.train_teacher") as train,
            ):
                fit_boundary(Path("weights"), Path("f60/seed0"), 5009, width)
            args = train.call_args.args
            self.assertEqual(args[2:4], (5009, 5))
            np.testing.assert_array_equal(args[4], x[2:4])
            np.testing.assert_array_equal(
                args[5], np.repeat(np.eye(2, dtype=bool), width // 2, axis=1)
            )
            self.assertEqual(train.call_args.kwargs["init"][0].shape, (592, width))

    def test_restore_changes_only_eligible_rows(self):
        a = Segment(
            np.arange(5), np.arange(5), np.eye(5), np.array([2, 3]), np.zeros((2, 592))
        )
        np.testing.assert_array_equal(a.restore(np.array([3, 2])), [0, 1, 3, 2, 4])
        np.testing.assert_array_equal(a.baseline, np.arange(5))
        for bad in ([2], [3, 4]):
            with self.assertRaises(ValueError):
                a.restore(np.array(bad))

    def test_pooled_summary_and_f60_means_are_distinct(self):
        samples = {}
        for i, r in enumerate(RUNS):
            for s in splits(r):
                # Disjoint folds with different supports. Extra seeds share f60 labels.
                y = np.array([[0, 1], [2, 3], [4, 4]][min(i, 2)])
                p = y if i < 4 or s == "test" else np.zeros_like(y)
                samples[r + " " + s] = (y, p)
        scores, metrics = aggregate(samples)
        self.assertEqual(metrics[POOLED]["n_samples"], 6)
        self.assertEqual(scores[POOLED], 1)
        self.assertAlmostEqual(scores[VAL], 2 / 15)
        self.assertAlmostEqual(scores[TEST], 1 / 5)

    def test_tied_pairs_do_not_count_as_wins(self):
        s = paired([0.3, 0.5, 0.4], [0.2, 0.6, 0.4])
        self.assertAlmostEqual(s["delta"], 0)
        self.assertEqual((s["wins"], s["ties"], s["losses"]), (1, 1, 1))
        self.assertEqual(paired([0.4] * 10, 0.4)["ci95"], [0, 0])

    def test_separate_seed_assignments(self):
        columns = [[0.4, 0.45], [0.35, 0.5], [0.45, 0.46]]
        expected = [sum(a) / 3 for a in product(*columns)]
        values = combinations(columns, 0.446)
        self.assertEqual(values["count"], 8)
        self.assertEqual(values["ge_previous"], sum(v >= 0.446 for v in expected))
        self.assertEqual(values["ge_044"], sum(v >= 0.44 for v in expected))
