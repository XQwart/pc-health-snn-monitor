"""Юнит- и интеграционные тесты для абляционных моделей, линейного бейзлайна и отчётного пайплайна."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import compare_runs as cr  # noqa: E402
import evaluate_forecaster as ef  # noqa: E402
from hybrid_model import HybridAnnNet, load_hybrid_bundle, save_ann_bundle  # noqa: E402
from output_code import DeltaOutputCode  # noqa: E402
from telemetry_encoder import MetricCode, TelemetryEncoder  # noqa: E402
from train_ablation_baselines import build_causal_delta_windows, predict_linear_ar  # noqa: E402


def _synthetic_encoder_and_code(n_metrics: int = 4) -> tuple[TelemetryEncoder, DeltaOutputCode]:
    metrics = [f"m{i}" for i in range(n_metrics)]
    encoder = TelemetryEncoder(
        [MetricCode(m, (0.0, 1.0, 2.0), (0.05, 0.1, 0.2)) for m in metrics]
    )
    code = DeltaOutputCode.from_encoder(encoder)
    return encoder, code


class AblationBaselineTests(unittest.TestCase):
    def test_linear_causal_windows_and_mask(self) -> None:
        rng = np.random.default_rng(1)
        values = np.cumsum(rng.normal(size=(40, 3)), axis=0)
        v_fill = np.zeros(3, dtype=np.float64)
        obs = np.ones((40, 3), dtype=np.bool_)
        obs[20:23, 1] = False

        win = build_causal_delta_windows(values, v_fill, np.array([5, 25]), window=16, obs_mask=obs)
        self.assertEqual(win.shape, (2, 3, 16))
        self.assertTrue(np.all(np.isfinite(win)))
        win_clean = build_causal_delta_windows(values, v_fill, np.array([25]), window=16, obs_mask=None)
        self.assertFalse(np.allclose(win[1, 1], win_clean[0, 1]))

        w = np.ones((3, 16), dtype=np.float64) * 0.1
        b = np.zeros(3, dtype=np.float64)
        pred = predict_linear_ar(values, v_fill, w, b, np.array([5, 25]), obs_mask=obs)
        self.assertEqual(pred.shape, (2, 3))

    def test_ann_bundle_roundtrip_and_detect_kind(self) -> None:
        _enc, code = _synthetic_encoder_and_code(n_metrics=4)
        for arch, head_mode in (("v1", "bce"), ("v1", "mlp"), ("v2", "mlp")):
            m = HybridAnnNet(code=code, host_arch=arch, head_mode=head_mode)
            x = torch.randn(4, len(code.metrics), 4, 16)
            out = m(x)
            expected_shape = (4, code.n_outputs) if head_mode == "bce" else (4, len(code.metrics))
            self.assertEqual(out.shape, expected_shape)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            m_v2 = HybridAnnNet(code=code, host_arch="v2", head_mode="mlp")
            d_mad = np.ones(len(code.metrics), dtype=np.float32)
            v_fill = np.zeros(len(code.metrics), dtype=np.float32)
            save_ann_bundle(tmp_path, m_v2, d_mad, v_fill)
            self.assertEqual(ef.detect_kind(tmp_path), "ann_hybrid")
            loaded, _ckpt = load_hybrid_bundle(tmp_path, code)
            x = torch.randn(3, len(code.metrics), 4, 16)
            p1 = m_v2.predict_deltas(x)
            p2 = loaded.predict_deltas(x)
            np.testing.assert_allclose(p1, p2, atol=1e-6)

    def test_bursty_mask_empirical_drop_rate(self) -> None:
        rng = np.random.default_rng(42)
        m30 = cr._make_bursty_mask((4532, 84), 0.30, rng)
        m50 = cr._make_bursty_mask((4532, 84), 0.50, rng)
        r30 = float(1.0 - m30.mean())
        r50 = float(1.0 - m50.mean())
        self.assertGreater(r30, 0.18)
        self.assertLess(r30, 0.28)
        self.assertGreater(r50, 0.28)
        self.assertLess(r50, 0.40)


if __name__ == "__main__":
    unittest.main()
