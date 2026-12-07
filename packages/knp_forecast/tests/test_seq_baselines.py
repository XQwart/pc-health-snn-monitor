"""Юнит-тесты последовательных бейзлайнов (GRU, LSTM, Transformer) и их интеграции."""

from __future__ import annotations

import json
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
from hybrid_model import build_hybrid_inputs, load_hybrid_bundle  # noqa: E402
from output_code import DeltaOutputCode  # noqa: E402
from seq_baselines import SequenceTelemetryNet, build_seq_model_for_dataset, save_seq_bundle  # noqa: E402


class SeqBaselinesTests(unittest.TestCase):
    def test_seq_shapes_causality_and_missing_gpu(self) -> None:
        rng = np.random.default_rng(7)
        values = np.cumsum(rng.normal(size=(50, 10)).astype(np.float32), axis=0)
        d_mad = np.ones(10, dtype=np.float32)
        v_fill = np.zeros(10, dtype=np.float32)
        obs = np.ones((50, 10), dtype=np.bool_)
        obs[:, [4, 5, 6, 7, 9]] = False  # эмулируем узел m100-796 без GPU

        x_t1 = build_hybrid_inputs(values, d_mad, v_fill, np.array([25]), window=16, obs_mask=obs)
        values_fut = values.copy()
        values_fut[26:] += 100.0
        x_t1_fut = build_hybrid_inputs(values_fut, d_mad, v_fill, np.array([25]), window=16, obs_mask=obs)
        np.testing.assert_allclose(x_t1, x_t1_fut)

        out_scale = np.array([0.4, 0.3], dtype=np.float32)
        for arch in ("gru", "lstm", "transformer"):
            m = build_seq_model_for_dataset(
                arch=arch,
                n_metrics=10,
                out_scale=out_scale,
                target_indices=(0, 4),
                window=16,
                d_model=32,
                num_layers=2,
                nhead=4,
                d_ctx=12,
                emb_dim=8,
                dropout=0.0,
            )
            m.eval()
            xt = torch.from_numpy(x_t1)
            out1 = m(xt)
            out2 = m(torch.from_numpy(x_t1_fut))
            self.assertEqual(out1.shape, (1, 2))
            self.assertTrue(torch.all(torch.isfinite(out1)))
            self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

            if arch == "transformer":
                seq_in = torch.randn(2, 16, m.d_model)
                seq_mod = seq_in.clone()
                seq_mod[:, 6:, :] += 50.0
                mask = m._causal_mask(16, seq_in.device, seq_in.dtype)
                with torch.no_grad():
                    self.assertIsNotNone(m.pos_emb)
                    o1 = m.backbone(seq_in + m.pos_emb, mask=mask)[:, 5, :]
                    o2 = m.backbone(seq_mod + m.pos_emb, mask=mask)[:, 5, :]
                self.assertTrue(torch.allclose(o1, o2, atol=1e-5))

        # Проверка roundtrip сохранения/загрузки и compare_runs._audit_any_run без внешних runs/
        code = DeltaOutputCode([f"m{i}" for i in range(6)], [(0.1, 0.2, 0.4) for _ in range(6)])
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            m6 = build_seq_model_for_dataset(
                arch="transformer",
                n_metrics=len(code.metrics),
                out_scale=np.ones(len(code.metrics), dtype=np.float32),
                window=16,
                d_model=32,
                num_layers=2,
                nhead=4,
                d_ctx=16,
                emb_dim=16,
                dropout=0.0,
            )
            save_seq_bundle(
                tmp_path,
                m6,
                np.ones(len(code.metrics), dtype=np.float32),
                np.zeros(len(code.metrics), dtype=np.float32),
            )
            (tmp_path / "run.json").write_text(json.dumps({"param_count": m6.active_parameter_count()}))
            (tmp_path / "summary.json").write_text(json.dumps({"val": {}}))
            self.assertEqual(ef.detect_kind(tmp_path), "ann_hybrid")
            loaded, _ = load_hybrid_bundle(tmp_path, code)
            self.assertIsInstance(loaded, SequenceTelemetryNet)
            x6 = torch.randn(3, len(code.metrics), 4, 16)
            np.testing.assert_allclose(m6.predict_deltas(x6), loaded.predict_deltas(x6), atol=1e-6)
            audit = cr._audit_any_run(tmp_path, tmp_path)
            self.assertTrue(audit["non_snn"])
            self.assertFalse(audit["altai_compatible"])
            self.assertIn("seq_transformer", audit["neuron_model"])


if __name__ == "__main__":
    unittest.main()
