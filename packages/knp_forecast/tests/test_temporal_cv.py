import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from audit_homeostatic_inputs import bounds
from temporal_coverage import coverage
from temporal_report import FOLDS, MODELS, SEEDS, collect, compare, intervals


class TemporalTests(unittest.TestCase):
    def test_missing_minutes_break_pairs(self):
        self.assertEqual(coverage([])["windows"], 0)
        c = coverage(np.array([1, 1, 2, 4, 8, 9, 10]) * 60000)
        self.assertEqual(
            (c["minutes"], c["segments"], c["windows"], c["longest"]), (6, 3, 3, 3)
        )

    def test_boundaries(self):
        end = 0
        for fold in FOLDS:
            b = bounds(fold, 16712, 0)
            self.assertEqual(b["fit"][1], b["cal"][0])
            self.assertEqual(b["cal"][1], b["val"][0])
            if end:
                self.assertEqual(end, b["val"][0])
            end = b["val"][1]
        self.assertEqual(end, 16712)

    def test_cached_labels_and_timestamps(self):
        raw = SimpleNamespace(
            rows=100,
            timestamps=np.arange(100) * 60000,
            values=np.zeros((100, 32)),
            metrics=[f"p{i}_core{j}_temp" for i in range(2) for j in range(16)],
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in FOLDS:
                a, b = bounds(fold, 100, 0)["val"]
                ts = raw.timestamps[a : b - 1]
                y = np.zeros_like(ts)
                for seed in SEEDS:
                    path = root / fold / f"seed{seed}"
                    path.mkdir(parents=True)
                    np.savez(path / "val.npz", ts=ts, y=y, **dict.fromkeys(MODELS, y))
            periods, _ = collect(raw, root)
            self.assertEqual(sum(p["windows"] for p in periods.values()), 37)
            for bad_ts, bad_y in ((ts + 60000, y), (ts, y + 1)):
                np.savez(
                    path / "val.npz", ts=bad_ts, y=bad_y, **dict.fromkeys(MODELS, y)
                )
                with self.assertRaises(AssertionError):
                    collect(raw, root)

    def test_seed_pooling_and_paired_draws(self):
        data = []
        for n in (100, 100, 200):
            y = np.arange(n) % 5
            p = np.tile(y, (3, len(MODELS), 1))
            p[1] = (p[1] + 1) % 5
            data.append((y, p))
        np.testing.assert_array_equal(intervals(data, 80), np.zeros((len(MODELS), 2)))
        self.assertAlmostEqual(compare(data)["base"]["primary"], 2 / 3)
