"""Юнит-тесты согласованного CPU-протокола, калибровки T_base, конвертации ПК и Parquet."""

from __future__ import annotations

import datetime as dt
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train_m100_classics as tc  # noqa: E402
from train_m100_cpu import load_segments as load_snn_segments, fit_baselines as fit_snn_baselines  # noqa: E402
import unified_format as uf  # noqa: E402


def _make_cpu_segment(
    *,
    n_steps: int = 10,
    values: np.ndarray | None = None,
    device_id: str = "m100-33",
    source: str = "m100",
    session_id: str = "seg0",
    t_base_c: float = 40.0,
    t0: dt.datetime | None = None,
) -> tc.TelemetrySegment:
    base_dt = t0 or dt.datetime(2022, 4, 19, 0, 0, tzinfo=dt.timezone.utc)
    ts_list = [(base_dt + dt.timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_steps)]
    ts_ms = np.array([int((base_dt + dt.timedelta(minutes=i)).timestamp() * 1000) for i in range(n_steps)], dtype=np.int64)
    if values is None:
        values = np.column_stack([
            np.linspace(40.0, 40.0 + n_steps - 1, n_steps),
            np.full(n_steps, 50.0),
            np.full(n_steps, 35.0),
        ])
    obs = np.isfinite(values)
    tgt_cpu = np.full(n_steps, np.nan, dtype=np.float64)
    if n_steps >= 2:
        tgt_cpu[:-1] = values[1:, 0]
    valid = np.zeros(n_steps, dtype=np.bool_)
    if n_steps >= 2:
        valid[:-1] = np.isfinite(tgt_cpu[:-1] - values[:-1, 0])
    delta = np.where(valid, tgt_cpu - values[:, 0], np.nan)
    nan_col = np.full(n_steps, np.nan, dtype=np.float64)
    return tc.TelemetrySegment(
        session_id=session_id,
        device_id=device_id,
        source=source,
        timestamps_str=tuple(ts_list),
        timestamps_ms=ts_ms,
        stages=tuple("" for _ in range(n_steps)),
        values_raw=values.astype(np.float64),
        obs_mask=obs,
        target_next_cpu=tgt_cpu,
        target_delta_cpu=delta,
        target_valid_cpu=valid,
        gpu_temp_c=nan_col,
        target_gpu_temp_c=nan_col,
        t_base_c=t_base_c,
    )


class TrainM100ClassicsTests(unittest.TestCase):
    def test_protocol_matches_train_m100_cpu_segments_and_t_base(self) -> None:
        table = pa.table({
            "device_id": ["b", "a", "a", "a", "a", "a"],
            "timestamp": [f"2022-04-01T00:{m:02d}:00Z" for m in (0, 0, 1, 3, 4, 5)],
            "cpu_temp_c": [30.0, 10.0, 11.0, 20.0, 21.0, 21.0],
            "cpu_util_pct": [50.0] * 6,
            "mem_used_pct": [None, 40.0, 40.0, 40.0, None, 40.0],
            "target_cpu_temp_c": [31.0, 12.0, 99.0, 22.0, 21.0, None],
        })
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "train.parquet"
            pq.write_table(table, p)
            snn_segs = load_snn_segments(p)
            cls_segs = tc.load_m100_segments(p)
            self.assertEqual([(d, len(v)) for d, v in snn_segs], [(s.device_id, len(s.values_raw)) for s in cls_segs])
            self.assertEqual(fit_snn_baselines(snn_segs), tc.fit_train_baselines(cls_segs))

            snn_deltas = []
            for _, v in snn_segs:
                d = v[:-1, 3] - v[:-1, 0]
                snn_deltas.append(d[np.isfinite(d)])
            cls_deltas = [s.target_delta_cpu[s.target_valid_cpu] for s in cls_segs]
            np.testing.assert_allclose(np.concatenate(snn_deltas), np.concatenate(cls_deltas))

    def test_causality_t_base_and_missingness_reset(self) -> None:
        vals = np.array([
            [np.nan, 40.0, 20.0],
            [42.0, 45.0, np.nan],
            [43.0, 50.0, 25.0],
            [44.0, 55.0, 30.0],
            [46.0, 60.0, 35.0],
        ], dtype=np.float64)
        seg_a = _make_cpu_segment(n_steps=5, values=vals, t_base_c=41.0)
        vals_fut = vals.copy()
        vals_fut[3:, 0] += 20.0
        seg_b = _make_cpu_segment(n_steps=5, values=vals_fut, t_base_c=41.0)

        v_fill = np.array([0.0, 40.0, 20.0], dtype=np.float64)
        fa = tc.build_causal_segment_features(seg_a, v_fill)
        fb = tc.build_causal_segment_features(seg_b, v_fill)

        np.testing.assert_allclose(fa["x_ffill"][:3], fb["x_ffill"][:3])
        np.testing.assert_allclose(fa["dx_ffill"][:3], fb["dx_ffill"][:3])
        np.testing.assert_allclose(fa["x_gbdt"][:3], fb["x_gbdt"][:3], equal_nan=True)
        # При пропуске mem_used_pct на шаге t=1 дельта на t=1 и t=2 в GBDT равна NaN, а в scaled-матрице обнулена
        self.assertTrue(np.isnan(fa["x_gbdt"][1, 5]))
        self.assertTrue(np.isnan(fa["x_gbdt"][2, 5]))

        mat = tc.make_scaled_linear_matrix(
            fa, np.zeros(3), np.ones(3), np.zeros(3), np.ones(3),
        )
        self.assertEqual(mat.shape, (5, 9))
        self.assertTrue(np.all(np.isfinite(mat)))
        self.assertEqual(mat[1, 2], 0.0)
        self.assertEqual(mat[1, 5], 0.0)
        self.assertEqual(mat[2, 5], 0.0)
        self.assertEqual(mat[1, 8], 0.0)

    def test_unseen_prefix_calibration_excludes_cal_rows_and_boundary(self) -> None:
        seg = _make_cpu_segment(n_steps=45, t_base_c=float("nan"), device_id="m100-30")
        eval_segs, manifest = tc.calibrate_prefix_segments(
            [seg], split_name="test_nodes", window_minutes=30, min_obs=15,
        )
        self.assertEqual(len(manifest), 1)
        self.assertEqual(manifest[0]["status"], "ok")
        self.assertEqual(manifest[0]["n_observations"], 30)
        self.assertAlmostEqual(manifest[0]["t_base_c"], 54.5)
        self.assertEqual(len(eval_segs), 1)
        self.assertEqual(eval_segs[0].timestamps_str[0], "2022-04-19T00:30:00Z")
        self.assertEqual(len(eval_segs[0].timestamps_ms), 15)
        self.assertEqual(int(eval_segs[0].target_valid_cpu.sum()), 14)

        # Недостаточно наблюдений -> устройство помечается и исключается из оценки
        short_seg = _make_cpu_segment(n_steps=10, t_base_c=float("nan"), device_id="m100-short")
        short_eval, short_manifest = tc.calibrate_prefix_segments(
            [short_seg], split_name="test_nodes", window_minutes=30, min_obs=15,
        )
        self.assertEqual(short_eval, [])
        self.assertEqual(short_manifest[0]["status"], "insufficient_calibration")

    def test_pc_preceding_calibration_duplicate_guard_and_unified_parquet(self) -> None:
        cols = ["timestamp", "device_id", "source", "stage", *uf.FEATURES]
        t_cal = dt.datetime(2026, 12, 4, 17, 20, tzinfo=dt.timezone.utc)
        t_exp = dt.datetime(2026, 12, 4, 17, 51, tzinfo=dt.timezone.utc)

        def _make_csv(start_dt: dt.datetime, n_min: int, dev: str, temp_val: float, stage: str) -> str:
            lines = [",".join(cols)]
            for m_idx in range(n_min):
                for s in range(60):
                    ts = (start_dt + dt.timedelta(minutes=m_idx, seconds=s)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    row_map = {f: "" for f in uf.FEATURES}
                    row_map["cpu_temp_c"] = f"{temp_val:.1f}"
                    row_map["cpu_temp_max_c"] = f"{temp_val + 2:.1f}"
                    row_map["cpu_util_pct"] = "25.0"
                    row_map["mem_used_pct"] = "40.0"
                    lines.append(",".join([ts, dev, "pc", stage, *(row_map[f] for f in uf.FEATURES)]))
            return "\n".join(lines)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cal_p = root / "pc4" / "calibration" / "pc4_cal.csv"
            exp_p = root / "pc4" / "experiment" / "pc4_exp.csv"
            cal_p.parent.mkdir(parents=True)
            exp_p.parent.mkdir(parents=True)
            cal_p.write_text(_make_csv(t_cal, 20, "pc4", 54.0, "idle"), encoding="utf-8")
            exp_p.write_text(_make_csv(t_exp, 10, "pc4", 60.0, "cpu_stress"), encoding="utf-8")

            pc_segs, sess_man, cal_man = tc.load_pc_segments([str(root / "pc4")], pc_out_dir=root / "pc_1m")
            self.assertEqual(len(pc_segs), 1)
            self.assertEqual(sess_man[0]["device_id"], "pc4")
            self.assertEqual(sess_man[0]["cpu_pairs"], 9)
            self.assertEqual(sess_man[0]["gpu_pairs"], 0)
            self.assertAlmostEqual(pc_segs[0].t_base_c, 54.0)
            self.assertEqual(cal_man[0]["n_observations"], 20)
            self.assertEqual(cal_man[0]["status"], "ok")

            # Единая схема Parquet + проверка согласованности ключей
            preds_dir = root / "predictions"
            p_a = np.full(len(pc_segs[0].timestamps_ms), 0.25, dtype=np.float64)
            p_z = np.zeros(len(pc_segs[0].timestamps_ms), dtype=np.float64)
            tc.save_unified_predictions_parquet(preds_dir / "ridge" / "pc.parquet", pc_segs, [p_a], "ridge", "v-test")
            tc.save_unified_predictions_parquet(preds_dir / "persistence" / "pc.parquet", pc_segs, [p_z], "persistence", "v-test")
            parity = tc.assert_protocol_parity(preds_dir, ["persistence", "ridge"], split="pc")
            self.assertEqual(parity["pairs"], 9)

            tbl = pq.read_table(preds_dir / "ridge" / "pc.parquet")
            self.assertEqual(tuple(tbl.column_names), tc.PREDICTION_COLUMNS)
            self.assertTrue(all(v is None for v in tbl["pred_gpu_temp_c"].to_pylist()))
            self.assertTrue(all(v is None for v in tbl["pred_delta_gpu_temp_c"].to_pylist()))

            # Дубликат временных меток разных файлов для одного ПК запрещён
            dup_p = root / "pc4" / "experiment" / "pc4_dup.csv"
            dup_p.write_text(_make_csv(t_exp, 6, "pc4", 61.0, "cpu_stress"), encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.load_pc_segments([str(root / "pc4")])

    def test_rnn_and_transformer_causality_bias_and_padding(self) -> None:
        torch.manual_seed(0)
        rng = np.random.default_rng(11)
        vals_a = 40.0 + np.cumsum(rng.normal(scale=0.3, size=(20, 3)), axis=0)
        vals_b = vals_a.copy()
        vals_b[11:, 0] += 25.0

        seg_a = _make_cpu_segment(n_steps=20, values=vals_a, t_base_c=40.0)
        seg_b = _make_cpu_segment(n_steps=20, values=vals_b, t_base_c=40.0)
        preproc = {
            "v_fill": np.array([0.0, 40.0, 40.0], dtype=np.float64),
            "x_mean": np.zeros(3, dtype=np.float64),
            "x_std": np.full(3, 3.0, dtype=np.float64),
            "dx_mean": np.zeros(3, dtype=np.float64),
            "dx_std": np.ones(3, dtype=np.float64),
            "y_scale": np.array([0.5], dtype=np.float64),
        }

        for arch in ("gru", "lstm"):
            rnn = tc.RecurrentClassicForecaster(arch=arch, in_dim=9, hidden=16, layers=2, dropout=0.0)
            rnn.eval()
            pa = tc.predict_recurrent_segments(rnn, [seg_a], preproc)[0]
            pb = tc.predict_recurrent_segments(rnn, [seg_b], preproc)[0]
            self.assertEqual(pa.shape, (20,))
            self.assertTrue(np.all(np.isfinite(pa)))
            np.testing.assert_allclose(pa[:11], pb[:11], atol=1e-6)

        trf = tc.TransformerClassicForecaster(in_dim=9, d_model=16, nhead=4, layers=2, window=12, dropout=0.0)
        trf.eval()
        ta = tc.predict_transformer_segments(trf, [seg_a], preproc, batch_size=7)[0]
        tb = tc.predict_transformer_segments(trf, [seg_b], preproc, batch_size=7)[0]
        self.assertEqual(ta.shape, (20,))
        self.assertTrue(np.all(np.isfinite(ta)))
        np.testing.assert_allclose(ta[:11], tb[:11], atol=1e-6)

        m = tc.eval_regression_metrics(np.array([1.0, -1.0]), np.array([0.0, 0.0]))
        self.assertAlmostEqual(m["bias"], 0.0)
        m2 = tc.eval_regression_metrics(np.array([2.0, 2.0]), np.array([1.0, 1.0]))
        self.assertAlmostEqual(m2["bias"], -1.0)

    def test_repo_demo_pc_sources_and_unified_format_check(self) -> None:
        sources = tc.discover_default_pc_sources()
        demo_csv = REPO_ROOT / "data" / "demo" / "pc2_demo_20261207.csv"
        self.assertIn(str(demo_csv), sources)
        with tempfile.TemporaryDirectory() as td:
            pc_out = Path(td) / "pc_1m"
            segs, sess_man, cal_man = tc.load_pc_segments(sources, pc_out_dir=pc_out)
            self.assertGreaterEqual(len(segs), 2)
            self.assertTrue(all(r["status"] == "ok" for r in sess_man))
            self.assertTrue(all(r["status"] == "ok" for r in cal_man))
            for out_csv in sorted(pc_out.glob("*.csv")):
                _, csv_rows = uf.read_csv(out_csv)
                self.assertEqual(uf.check_rows(csv_rows, step_s=60), [])

    def test_duplicate_timestamp_raises(self) -> None:
        table = pa.table({
            "device_id": ["m100-33", "m100-33"],
            "timestamp": ["2022-04-01T00:00:00Z", "2022-04-01T00:00:00Z"],
            "cpu_temp_c": [40.0, 41.0],
            "cpu_util_pct": [10.0, 10.0],
            "mem_used_pct": [20.0, 20.0],
            "target_cpu_temp_c": [41.0, 41.0],
        })
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup.parquet"
            pq.write_table(table, p)
            with self.assertRaises(ValueError):
                tc.load_m100_segments(p)


if __name__ == "__main__":
    unittest.main()
