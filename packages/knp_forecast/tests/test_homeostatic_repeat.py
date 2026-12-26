import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import repeat_homeostatic as runner
from audit_homeostatic import metrics, period_utc, simulate_votes
from audit_homeostatic_inputs import bounds, targets


class RepeatTests(unittest.TestCase):
    def test_epoch_milliseconds(self):
        self.assertEqual(
            period_utc(np.array([0, 60_000, 120_000])),
            ["1970-01-01T00:00", "1970-01-01T00:02"],
        )

    def test_from_scratch(self):
        import tempfile

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "train_hidden") as h,
            patch.object(runner, "export") as export,
            patch.object(runner, "train") as g,
            patch.object(runner, "candidate") as cal,
        ):
            out = Path(tmp) / "f60" / "seed2"
            out.parent.mkdir()
            src = runner.MEM / "f60/ordinal"
            runner.fit(out)
            h.assert_called_once_with(src, out, 2, quantize_between_epochs=False)
            export.assert_called_once_with(src, out)
            g.assert_called_once_with(
                src, out, 2, "global", quantize_between_epochs=False
            )
            self.assertEqual([x.args[-1] for x in cal.call_args_list], [1, 2, 3, 4, 5])

    def test_thresholds_and_alignment(self):
        sensors = [f"p{p}_core{i}_temp" for p in (0, 1) for i in range(16)] + [
            "gpu0_core_temp"
        ]
        t = np.array([50, 49, 49.5, 51, 54, 60])
        x = np.column_stack([np.tile(t[:, None], (1, 32)), 100 * t])
        np.testing.assert_array_equal(targets(x, sensors), np.arange(5))
        with self.assertRaises(ValueError):
            targets(x[:, 1:], sensors[1:])

    def test_rolling_boundaries(self):
        counts = []
        last = 0
        for fold in ["f40", "f50", "f60"]:
            s = bounds(fold, 16712, 4532)
            self.assertEqual(s["fit"][1], s["cal"][0])
            self.assertEqual(s["cal"][1], s["val"][0])
            a, b = s["val"]
            self.assertGreaterEqual(a, last)
            last = b
            counts.append(b - a - 1)
            self.assertEqual("test" in s, fold == "f60")
        self.assertEqual(counts, [1670, 1671, 3341])
        self.assertEqual(s["test"], (0, 4532))

    def test_five_class_macro_and_missing_classes(self):
        y = np.array([0, 0, 1, 1, 2, 3, 4])
        p = np.array([0, 0, 0, 1, 1, 3, 4])
        m = metrics(y, p)
        np.testing.assert_allclose(m["f1"], [4 / 5, 1 / 2, 0, 1, 1])
        self.assertAlmostEqual(m["macro_f1"], 0.66)
        self.assertEqual(metrics(y * 0, y * 0)["macro_f1"], 0.2)
        for v in [p[:-1], p + 1, p.astype(float)]:
            with self.assertRaises(ValueError):
                metrics(y, v)

    def test_reset_and_tie_break(self):
        cur = np.zeros((2, 50), np.int32)
        cur[0, [0, 1, 10, 20, 30, 40]] = [-1, 1, 2, 3, 4, 5]
        votes = simulate_votes(cur, np.full(50, 5))
        np.testing.assert_array_equal(votes, [[2, 3, 5, 5, 10], [0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(votes.argmax(1), [4, 0])
