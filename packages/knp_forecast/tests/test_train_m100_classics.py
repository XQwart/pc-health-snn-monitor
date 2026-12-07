"""Юнит-тесты каузальных признаков, конвертации записей ПК и единого формата прогнозов."""

from __future__ import annotations

import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train_m100_classics as tc  # noqa: E402
import unified_format as uf  # noqa: E402


def _make_segment(
    *,
    n_steps: int = 8,
    values: np.ndarray | None = None,
    device_id: str = "m100-796",
    source: str = "m100",
    session_id: str = "seg0",
) -> tc.TelemetrySegment:
    t0 = dt.datetime(2022, 4, 19, 0, 0, tzinfo=dt.timezone.utc)
    ts_list = [(t0 + dt.timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_steps)]
    ts_ms = np.array([int((t0 + dt.timedelta(minutes=i)).timestamp() * 1000) for i in range(n_steps)], dtype=np.int64)
    if values is None:
        values = np.tile(np.arange(10, dtype=np.float64) + 30.0, (n_steps, 1))
    obs = np.isfinite(values)
    tgt_next = np.full((n_steps, 2), np.nan, dtype=np.float64)
    tgt_next[:-1, 0] = values[1:, tc.TARGET_FEAT_IDX[0]]
    tgt_next[:-1, 1] = values[1:, tc.TARGET_FEAT_IDX[1]]
    cur_t = values[:, list(tc.TARGET_FEAT_IDX)]
    valid = np.isfinite(cur_t) & np.isfinite(tgt_next)
    tgt_delta = np.where(valid, tgt_next - cur_t, np.nan)
    return tc.TelemetrySegment(
        session_id=session_id,
        device_id=device_id,
        source=source,
        timestamps_str=tuple(ts_list),
        timestamps_ms=ts_ms,
        stages=tuple("" for _ in range(n_steps)),
        values_raw=values,
        obs_mask=obs,
        target_next=tgt_next,
        target_delta=tgt_delta,
        target_valid=valid,
    )


class TrainM100ClassicsTests(unittest.TestCase):
    def test_causality_and_gpuless_scaling(self) -> None:
        vals = np.tile(np.linspace(20.0, 50.0, 10), (10, 1))
        vals[:, list(tc.GPU_FEAT_IDX)] = np.nan
        vals[0, 0] = np.nan  # пропуск CPU в начале сегмента подменяется train median v_fill
        seg = _make_segment(n_steps=10, values=vals)
        v_fill = np.full(10, 42.0, dtype=np.float64)

        feats_a = tc.build_causal_segment_features(seg, v_fill)
        vals_fut = vals.copy()
        vals_fut[6:, 0] += 33.0
        seg_fut = _make_segment(n_steps=10, values=vals_fut)
        feats_b = tc.build_causal_segment_features(seg_fut, v_fill)

        np.testing.assert_allclose(feats_a["x_ffill"][:6], feats_b["x_ffill"][:6])
        np.testing.assert_allclose(feats_a["dx_ffill"][:6], feats_b["dx_ffill"][:6])
        np.testing.assert_allclose(feats_a["x_gbdt"][:6], feats_b["x_gbdt"][:6], equal_nan=True)
        self.assertEqual(feats_a["x_ffill"][0, 0], 42.0)

        x_mean = np.full(10, 40.0)
        x_std = np.full(10, 2.0)
        dx_mean = np.zeros(10)
        dx_std = np.ones(10)
        mat = tc.make_scaled_linear_matrix(feats_a, x_mean, x_std, dx_mean, dx_std)
        self.assertEqual(mat.shape, (10, 30))
        self.assertTrue(np.all(np.isfinite(mat)))
        for gi in tc.GPU_FEAT_IDX:
            self.assertTrue(np.all(mat[:, gi] == 0.0))
            self.assertTrue(np.all(mat[:, 10 + gi] == 0.0))
            self.assertTrue(np.all(mat[:, 20 + gi] == 0.0))

    def test_pc_csv_targets_before_ffill_and_limit(self) -> None:
        cols = [
            "timestamp",
            "device_id",
            "source",
            "stage",
            *tc.COMMON_FEATURES,
            "cpu_freq_mhz",
            "cpu_throttle_cnt",
        ]
        t0 = dt.datetime(2026, 12, 5, 10, 0, tzinfo=dt.timezone.utc)
        lines = [",".join(cols)]
        for m_idx, cnt in ((0, 35), (1, 10), (5, 35)):
            for s in range(cnt):
                ts = (t0 + dt.timedelta(minutes=m_idx, seconds=s)).strftime("%Y-%m-%dT%H:%M:%SZ")
                vals = {f: f"{50.0 + m_idx:.1f}" for f in tc.COMMON_FEATURES}
                vals["gpu_throttle_reasons"] = "2" if m_idx == 5 else "0"
                row = [ts, "pc2", "pc", "normal", *[vals[f] for f in tc.COMMON_FEATURES], "3000", "0"]
                lines.append(",".join(row))

        rows = tc.convert_pc_csv_text_to_minute_rows("\n".join(lines), min_samples_per_min=30, fill_limit_min=3)
        self.assertEqual(len(rows), 6)
        self.assertTrue(math.isnan(rows[0]["target_cpu_temp_c"]))
        self.assertTrue(math.isnan(rows[0]["target_gpu_temp_c"]))
        self.assertEqual(rows[1]["cpu_temp_c"], 50.0)
        self.assertEqual(rows[2]["cpu_temp_c"], 50.0)
        self.assertEqual(rows[3]["cpu_temp_c"], 50.0)
        self.assertTrue(math.isnan(rows[4]["cpu_temp_c"]))
        self.assertTrue(math.isnan(rows[1]["gpu_throttle_reasons"]))
        self.assertEqual(rows[5]["gpu_throttle_reasons"], 2.0)

    def test_repo_demo_pc_sources_and_unified_format_check(self) -> None:
        sources = tc.discover_default_pc_sources()
        demo_csv = REPO_ROOT / "data" / "demo" / "pc2_demo_20261207.csv"
        self.assertIn(str(demo_csv), sources)
        with tempfile.TemporaryDirectory() as td:
            pc_out = Path(td) / "pc_1m"
            segs, manifest = tc.load_pc_segments([str(demo_csv)], pc_out_dir=pc_out)
            self.assertEqual(len(segs), 1)
            self.assertEqual(manifest[0]["minutes"], 10)
            self.assertEqual(manifest[0]["cpu_pairs"], 8)
            self.assertEqual(manifest[0]["gpu_pairs"], 8)
            out_csv = pc_out / "pc2_demo_20261207_1min.csv"
            _, csv_rows = uf.read_csv(out_csv)
            self.assertEqual(uf.check_rows(csv_rows, step_s=60), [])

    def test_unified_parquet_nulls_gpu_when_absent(self) -> None:
        vals = np.tile(np.linspace(30.0, 40.0, 10), (5, 1))
        vals[:, list(tc.GPU_FEAT_IDX)] = np.nan
        seg = _make_segment(n_steps=5, values=vals, device_id="m100-796")
        pred_delta = np.full((5, 2), 0.75, dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "test_nodes.parquet"
            stats = tc.save_unified_predictions_parquet(out_p, [seg], [pred_delta], "ridge", "v-test")
            self.assertEqual(stats["rows"], 5)
            self.assertEqual(stats["cpu_valid_targets"], 4)
            self.assertEqual(stats["gpu_valid_targets"], 0)

            tbl = pq.read_table(out_p)
            self.assertEqual(tuple(tbl.column_names), tc.PREDICTION_COLUMNS)
            self.assertTrue(all(v is not None for v in tbl["pred_cpu_temp_c"].to_pylist()))
            self.assertTrue(all(v is not None for v in tbl["pred_delta_cpu_temp_c"].to_pylist()))
            self.assertTrue(all(v is None for v in tbl["gpu_temp_c"].to_pylist()))
            self.assertTrue(all(v is None for v in tbl["pred_gpu_temp_c"].to_pylist()))
            self.assertTrue(all(v is None for v in tbl["pred_delta_gpu_temp_c"].to_pylist()))

    def test_rnn_and_transformer_causality_and_padding(self) -> None:
        torch.manual_seed(0)
        rng = np.random.default_rng(11)
        vals_a = 40.0 + np.cumsum(rng.normal(scale=0.3, size=(20, 10)), axis=0)
        vals_a[:, list(tc.GPU_FEAT_IDX)] = np.nan
        vals_b = vals_a.copy()
        vals_b[11:, 0] += 25.0

        seg_a = _make_segment(n_steps=20, values=vals_a, device_id="m100-796")
        seg_b = _make_segment(n_steps=20, values=vals_b, device_id="m100-796")
        preproc = {
            "v_fill": np.full(10, 40.0, dtype=np.float64),
            "x_mean": np.full(10, 40.0, dtype=np.float64),
            "x_std": np.full(10, 3.0, dtype=np.float64),
            "dx_mean": np.zeros(10, dtype=np.float64),
            "dx_std": np.ones(10, dtype=np.float64),
            "y_scale": np.array([0.5, 0.5], dtype=np.float64),
        }

        for arch in ("gru", "lstm"):
            rnn = tc.RecurrentClassicForecaster(arch=arch, in_dim=30, hidden=16, layers=2, dropout=0.0)
            rnn.eval()
            pa = tc.predict_recurrent_segments(rnn, [seg_a], preproc)[0]
            pb = tc.predict_recurrent_segments(rnn, [seg_b], preproc)[0]
            self.assertEqual(pa.shape, (20, 2))
            self.assertTrue(np.all(np.isfinite(pa)))
            np.testing.assert_allclose(pa[:11], pb[:11], atol=1e-6)

        trf = tc.TransformerClassicForecaster(in_dim=30, d_model=16, nhead=4, layers=2, window=12, dropout=0.0)
        trf.eval()
        ta = tc.predict_transformer_segments(trf, [seg_a], preproc, batch_size=7)[0]
        tb = tc.predict_transformer_segments(trf, [seg_b], preproc, batch_size=7)[0]
        self.assertEqual(ta.shape, (20, 2))
        self.assertTrue(np.all(np.isfinite(ta)))
        np.testing.assert_allclose(ta[:11], tb[:11], atol=1e-6)

        trf.train()
        xb1 = torch.randn(2, 12, 30)
        pm = torch.zeros((2, 12), dtype=torch.bool)
        pm[:, :11] = True
        xb2 = xb1.clone()
        xb2[:, :11, :] += 500.0
        trf.eval()
        with torch.no_grad():
            o1 = trf(xb1, pm)
            o2 = trf(xb2, pm)
        self.assertTrue(torch.all(torch.isfinite(o1)))
        self.assertTrue(torch.allclose(o1, o2, atol=1e-6))

        trf.zero_grad()
        loss = (trf(xb1, pm) ** 2).mean()
        loss.backward()
        for p in trf.parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)))


if __name__ == "__main__":
    unittest.main()
