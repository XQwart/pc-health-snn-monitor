import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from temporal_compare13 import ALL, EXTRA, GRID, MODELS, merge
from temporal_report import compare, intervals


class ExtendedTemporalTests(unittest.TestCase):
    def test_exact_grid_and_identity(self):
        self.assertEqual(len(set(ALL)), 13)
        self.assertEqual(len(set(GRID)), 9)
        self.assertEqual(ALL[:6], MODELS)
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            dest = src / "extended"
            dest.mkdir()
            ts = np.arange(5) * 60000
            y = np.arange(5)
            np.savez(src / "val.npz", ts=ts, y=y, **dict.fromkeys(MODELS, y))
            for name in EXTRA:
                np.savez(dest / f"{name}.npz", ts=ts, y=y, pred=y)
            merge(src, dest)
            with np.load(dest / "val.npz") as result:
                self.assertEqual(set(result.files), {"ts", "y", *ALL})
            for bad_ts, bad_y in ((ts + 60000, y), (ts, 4 - y)):
                np.savez(dest / "pair.npz", ts=bad_ts, y=bad_y, pred=y)
                with self.assertRaises(AssertionError):
                    merge(src, dest)

    def test_reference_intervals(self):
        y = np.arange(300) % 5
        pred = np.tile(y, (3, len(ALL), 1))
        pred[:, ALL.index("fixed")] = (y + 1) % 5
        data = [(y, pred)] * 3
        scores = compare(data, ALL)
        self.assertEqual(scores["fixed"]["delta_ci"], [-1, -1])
        ci = intervals(data, 100, reference=ALL.index("fixed"))
        self.assertEqual(ci[0], [1, 1])
        self.assertEqual(ci[ALL.index("fixed")], [0, 0])
        self.assertEqual(scores["pair"]["primary"], 1)
