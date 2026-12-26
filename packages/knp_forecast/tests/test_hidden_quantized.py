import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare_hidden_quantized as comparison
import numpy as np
import run_epoch_quantized as runner


class HiddenQuantizedTests(unittest.TestCase):
    def test_only_global_is_trained_without_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "new/f60/seed1"
            out.parent.mkdir(parents=True)
            frozen = root / "both/f60/seed1"
            (frozen / "global").mkdir(parents=True)
            weights = np.eye(2, dtype=np.float32)
            for name in runner.hidden_files("f60"):
                (frozen / name).write_text(name)
            np.savez(frozen / "global/epoch1.npz", weights=weights)
            np.savez(
                frozen / "global/initial.npz", weights=weights, head_mask=weights > 0
            )

            def train(src, folder, seed, stage, *, quantize_between_epochs):
                self.assertEqual(
                    (seed, stage, quantize_between_epochs), (1, "global", False)
                )
                comparison.verify_hidden(folder, frozen)
                (folder / "global").mkdir()
                for path in (frozen / "global").iterdir():
                    (folder / "global" / path.name).write_bytes(path.read_bytes())

            with (
                patch.object(runner, "BOTH", root / "both"),
                patch.object(runner, "BASE", root / "both"),
                patch.object(runner, "train", side_effect=train) as global_train,
                patch.object(runner, "train_hidden") as hidden_train,
                patch.object(runner, "export") as export,
                patch.object(runner, "candidate") as calibrate,
            ):
                runner.fit(out, hidden_only=True)
                global_train.assert_called_once()
                hidden_train.assert_not_called()
                export.assert_not_called()
                self.assertEqual(
                    [call.args[-1] for call in calibrate.call_args_list],
                    [1, 2, 3, 4, 5],
                )
            (out / "fit_hidden.npz").write_text("wrong seed")
            with self.assertRaises(ValueError):
                comparison.verify_hidden(out, frozen)

    def test_test_period_only_in_f60(self):
        for fold in ["f40", "f50"]:
            self.assertNotIn("test_hidden.npz", runner.hidden_files(fold))
        self.assertIn("test_hidden.npz", runner.hidden_files("f60"))

    def test_shared_test_windows(self):
        y = np.arange(120) % 5
        a = {
            "y": y,
            "timestamps": np.arange(len(y)),
            comparison.REF: y,
            comparison.FULL: (y + 1) % 5,
            comparison.NEW: y,
        }
        b = {**a, comparison.NEW: (y + 1) % 5}
        intervals = comparison.test_intervals([a, a, b])
        np.testing.assert_allclose(intervals[comparison.REF], [-1 / 3] * 2)
        np.testing.assert_allclose(intervals[comparison.FULL], [2 / 3] * 2)
        with self.assertRaises(AssertionError):
            comparison.test_intervals([a, {**b, "timestamps": a["timestamps"] + 1}])

    def test_bootstrap_keeps_models_paired(self):
        y = np.arange(135) % 5
        pred = y.copy()
        pred[60:] += 1
        pred %= 5
        a = {
            "y": y,
            "timestamps": np.arange(len(y)),
            **dict.fromkeys(comparison.VARIANTS, pred),
        }
        for bounds in comparison.test_intervals([a, a, a]).values():
            np.testing.assert_equal(bounds, [0, 0])
