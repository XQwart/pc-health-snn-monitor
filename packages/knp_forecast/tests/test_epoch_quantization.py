import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from epoch_quantization import project
from export_native_altai import quantize_head_weights
from train_hybrid10 import initialize_width, train_teacher


class EpochQuantizationTests(unittest.TestCase):
    def test_mask_scale_sign_and_export(self):
        w, mask = initialize_width(4, 8)
        w[:, 0] *= 0.02
        w[:, 1] *= 15
        before = w.copy()
        q, codes, scales = project(w, mask)
        expected, _ = quantize_head_weights(w, head_mask=mask)
        np.testing.assert_array_equal(w, before)
        np.testing.assert_array_equal(codes, expected)
        np.testing.assert_array_equal(q, (codes / scales).astype(np.float32))
        self.assertEqual(q.dtype, np.float32)
        np.testing.assert_array_equal(np.sign(w), np.sign(q))
        self.assertTrue((abs(q).max(0) <= abs(w).max(0)).all())
        self.assertFalse(np.array_equal(w, q))
        for c, active in zip(codes.T, mask.T):
            self.assertLessEqual(len(np.unique(abs(c[active]))), 4)
            self.assertLessEqual(abs(c).max(), 96)

    def test_empty_current_column(self):
        w, mask = initialize_width(4, 2)
        w[:, 0] = 0
        q, codes, _ = project(w, mask)
        self.assertFalse(q[:, 0].any())
        self.assertFalse(codes[:, 0].any())
        w[0, 0] = np.inf
        with self.assertRaises(ValueError):
            project(w, mask)

    def test_feedback_to_both_knp_and_teacher(self):
        memory = np.eye(3, 336, dtype=np.uint8)
        teacher = np.ones((3, 4), dtype=bool)
        initial, mask = initialize_width(0, 4)
        inputs, rewards, outputs = [], [], []

        def reward_fn(x, w, eligible, seed, epoch):
            rewards.append(w.copy())
            return eligible

        def helper(args):
            _, wd, weights, _, output, spikes, *_ = args
            inputs.append(np.fromfile(weights, np.float32).reshape(mask.shape))
            outputs.append(inputs[-1] * 0.89 + initial * 0.05)
            outputs[-1].tofile(output)
            memory.tofile(wd / "spikes.mem.u8")
            np.ones(teacher.shape, np.uint8).tofile(spikes)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("train_hybrid10.run_helper", side_effect=helper),
        ):
            root = Path(tmp)
            (root / "knp_workdir").mkdir()
            (root / "knp_workdir/config.txt").write_text("")
            dest = root / "layer"
            train_teacher(
                root,
                dest,
                0,
                3,
                memory,
                teacher,
                ticks=1,
                reward_fn=reward_fn,
                quantize_between_epochs=True,
            )
            np.testing.assert_array_equal(inputs[0], initial)
            rows = json.loads((dest / "training.json").read_text())["epochs"]
            for i, out in enumerate(outputs, 1):
                np.testing.assert_array_equal(inputs[i - 1], rewards[i - 1])
                with np.load(dest / f"epoch{i}.npz") as z:
                    np.testing.assert_array_equal(z["weights"], out)
                if i < 3:
                    q, codes, scales = project(out, mask)
                    np.testing.assert_array_equal(inputs[i], q)
                    self.assertGreater(rows[i - 1]["projection_mae"], 0)
                    with np.load(dest / f"transition{i}.npz") as z:
                        np.testing.assert_array_equal(codes, z["codes"])
                        np.testing.assert_array_equal(scales, z["scales"])
            self.assertFalse((dest / "transition3.npz").exists())
            self.assertNotIn("projection_mae", rows[-1])
