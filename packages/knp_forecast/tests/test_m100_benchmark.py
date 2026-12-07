"""Тесты для выборки M100 (data/m100_apr2022) и пайплайна m100_benchmark."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import m100_benchmark as mb  # noqa: E402
from hybrid_model import build_hybrid_inputs  # noqa: E402
from telemetry_encoder import TelemetryEncoder  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "m100_apr2022"


def _make_synthetic_segment(device_id: str, n_steps: int = 120, *, missing_gpu: bool = False) -> mb.M100Segment:
    rng = np.random.default_rng(13 if missing_gpu else 7)
    t0_ms = 1_650_000_000_000
    ts = np.arange(n_steps, dtype=np.int64) * 60_000 + t0_ms
    raw = 40.0 + np.cumsum(rng.normal(scale=0.3, size=(n_steps, len(mb.M100_FEATURES))), axis=0).astype(np.float32)
    raw[:, 9] = 0.0
    if missing_gpu:
        raw[:, list(mb.M100_GPU_FEAT_IDX)] = np.nan
    v_fill = np.full(len(mb.M100_FEATURES), 40.0, dtype=np.float32)
    v_clean, obs = mb._causal_ffill_matrix(raw, v_fill)
    delta = np.zeros((n_steps, 2), dtype=np.float32)
    valid = np.zeros((n_steps, 2), dtype=np.bool_)
    delta[:-1, 0] = raw[1:, 0] - raw[:-1, 0]
    valid[:-1, 0] = np.isfinite(delta[:-1, 0])
    if not missing_gpu:
        delta[:-1, 1] = raw[1:, 4] - raw[:-1, 4]
        valid[:-1, 1] = np.isfinite(delta[:-1, 1])
    return mb.M100Segment(
        device_id=device_id,
        timestamps=ts,
        values_raw=raw,
        v_clean=v_clean,
        obs_mask=obs,
        target_delta=delta,
        target_valid=valid,
    )


class M100BenchmarkTests(unittest.TestCase):
    def test_m100_split_counts_and_missing_gpu_node(self) -> None:
        required = [DATA_DIR / f"{s}.parquet" for s in ("train", "val", "test_time", "test_nodes")]
        if not all(p.exists() for p in required):
            self.skipTest(f"M100 dataset not found in {DATA_DIR}")

        train_segs, v_fill = mb.load_m100_segments(DATA_DIR / "train.parquet", v_fill=None)
        val_segs, _ = mb.load_m100_segments(DATA_DIR / "val.parquet", v_fill=v_fill)
        tt_segs, _ = mb.load_m100_segments(DATA_DIR / "test_time.parquet", v_fill=v_fill)
        tn_segs, _ = mb.load_m100_segments(DATA_DIR / "test_nodes.parquet", v_fill=v_fill)

        def _valid_counts(segs):
            v = np.vstack([s.target_valid for s in segs])
            return int(v[:, 0].sum()), int(v[:, 1].sum())

        self.assertEqual(_valid_counts(train_segs), (362_502, 362_431))
        self.assertEqual(_valid_counts(val_segs), (80_626, 80_613))
        self.assertEqual(_valid_counts(tt_segs), (161_266, 161_140))
        self.assertEqual(_valid_counts(tn_segs), (46_076, 34_530))

        n796 = [s for s in tn_segs if s.device_id == "m100-796"]
        self.assertEqual(len(n796), 1)
        self.assertEqual(int(n796[0].target_valid[:, 0].sum()), 11_519)
        self.assertEqual(int(n796[0].target_valid[:, 1].sum()), 0)
        self.assertFalse(np.any(n796[0].obs_mask[:, list(mb.M100_GPU_FEAT_IDX)]))

    def test_m100_fast_encoder_and_window_slice_equivalence(self) -> None:
        if (DATA_DIR / "train.parquet").exists() and (DATA_DIR / "test_nodes.parquet").exists():
            train_segs, v_fill = mb.load_m100_segments(DATA_DIR / "train.parquet", v_fill=None)
            tn_segs, _ = mb.load_m100_segments(DATA_DIR / "test_nodes.parquet", v_fill=v_fill)
            fit_segs = train_segs[:3]
            check_segs = (tn_segs[0], tn_segs[2])
        else:
            fit_segs = [_make_synthetic_segment("m100-33", n_steps=180, missing_gpu=False)]
            v_fill = np.nanmedian(fit_segs[0].values_raw, axis=0).astype(np.float32)
            check_segs = (
                _make_synthetic_segment("m100-30", n_steps=80, missing_gpu=False),
                _make_synthetic_segment("m100-796", n_steps=80, missing_gpu=True),
            )

        d_mad, _ = mb.compute_m100_stats(fit_segs)
        enc_segs = [{m: seg.values_raw[:, j] for j, m in enumerate(mb.M100_FEATURES)} for seg in fit_segs]
        encoder = TelemetryEncoder.fit(enc_segs, mb.M100_FEATURES, n_level_neurons=16)

        for test_seg in check_segs:
            sub = mb.M100Segment(
                device_id=test_seg.device_id,
                timestamps=test_seg.timestamps[:80],
                values_raw=test_seg.values_raw[:80],
                v_clean=test_seg.v_clean[:80],
                obs_mask=test_seg.obs_mask[:80],
                target_delta=test_seg.target_delta[:80],
                target_valid=test_seg.target_valid[:80],
            )
            fast_sp = mb.encode_m100_telemetry_fast(encoder, sub)
            encoder.reset()
            ref_sp = np.zeros_like(fast_sp)
            for t in range(len(sub.values_raw)):
                sample = {m: float(sub.values_raw[t, j]) for j, m in enumerate(mb.M100_FEATURES)}
                ref_sp[t, encoder.encode(sample)] = 1
            self.assertTrue(np.array_equal(fast_sp, ref_sp), f"Fast encoder mismatch on {sub.device_id}")

        sub_segs = [
            mb.M100Segment(
                device_id=s.device_id,
                timestamps=s.timestamps[:40],
                values_raw=s.values_raw[:40],
                v_clean=s.v_clean[:40],
                obs_mask=s.obs_mask[:40],
                target_delta=s.target_delta[:40],
                target_valid=s.target_valid[:40],
            )
            for s in check_segs
        ]
        v_all, o_all, idx_t, _, _ = mb._build_window_store(sub_segs, window=16)
        check_rows = np.array([0, 1, 5, 15, 16, 17, 30], dtype=np.int64)
        x_torch = mb._slice_hybrid_batch_torch(
            v_all,
            o_all,
            idx_t[check_rows],
            torch.from_numpy(d_mad),
            torch.from_numpy(v_fill),
            window=16,
            augment=False,
        ).numpy()
        x_ref = build_hybrid_inputs(sub_segs[0].values_raw, d_mad, v_fill, check_rows, window=16)
        np.testing.assert_allclose(x_torch, x_ref, atol=5e-5)


if __name__ == "__main__":
    unittest.main()
