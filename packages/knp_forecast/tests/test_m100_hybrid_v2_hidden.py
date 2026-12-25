import unittest

import numpy as np
import torch

import altai_hardware as ah
from output_code import DeltaOutputCode
from torch_altai import altai_layers_from_spec, export_to_altai_spec, forward_altai_layers
from train_m100_cpu import TARGET, TEMP_THRESHOLDS
from train_torch_altai import EndToEndHybridV2


def _make_m100_model(
    *,
    hidden_do_not_save: bool,
    hidden_size: int = 16,
    seed: int = 42,
) -> EndToEndHybridV2:
    torch.manual_seed(seed)
    code = DeltaOutputCode([TARGET], [TEMP_THRESHOLDS])
    return EndToEndHybridV2(
        code,
        window=16,
        f_m=12,
        b_bits=3,
        alpha1=1.2,
        head_layers=2,
        n_input_metrics=3,
        level_context=True,
        hidden_size=hidden_size,
        hidden_do_not_save=hidden_do_not_save,
    )


class M100HybridV2HiddenTests(unittest.TestCase):
    def test_variants_b_and_c_share_exact_init_and_optimize_without_stdp(self):
        b = _make_m100_model(hidden_do_not_save=True, hidden_size=16, seed=42)
        c = _make_m100_model(hidden_do_not_save=False, hidden_size=16, seed=42)

        b_params = dict(b.named_parameters())
        c_params = dict(c.named_parameters())
        self.assertEqual(list(b_params.keys()), list(c_params.keys()))
        for name in b_params:
            self.assertTrue(
                torch.equal(b_params[name], c_params[name]),
                f"Initial parameter mismatch for {name}",
            )

        self.assertEqual(b.hidden_snn.out_features, 16)
        self.assertEqual(c.hidden_snn.out_features, 16)
        self.assertTrue(b.hidden_snn.do_not_save)
        self.assertFalse(c.hidden_snn.do_not_save)
        self.assertTrue(b.output_snn.do_not_save)
        self.assertTrue(c.output_snn.do_not_save)

        x = torch.rand(2, 8, 3, 5, 16)
        x[:, :, :, 3, :] = 1.0
        for model in (b, c):
            model.zero_grad(set_to_none=True)
            sp, pred, logits, next_h, _ = model.forward_seq_state(x)
            self.assertEqual(sp.shape, (2, 8, 14))
            self.assertEqual(pred.shape, (2, 8, 1))
            self.assertEqual(next_h.shape, (2, 16))
            soft_pred = model.decoder(torch.sigmoid(4.0 * logits))
            ((soft_pred - 0.3).square().mean() + logits.square().mean()).backward()
            self.assertGreater(torch.count_nonzero(model.host.conv1.weight.grad).item(), 0)
            self.assertGreater(torch.count_nonzero(model.hidden_snn.weight.grad).item(), 0)
            self.assertGreater(torch.count_nonzero(model.output_snn.weight.grad).item(), 0)
            self.assertGreater(torch.count_nonzero(model.decoder.weight.grad).item(), 0)
            model.clamp_hardware_bounds()
            model.hidden_snn.calibrate_to_integer_scale(weight_cap=32.0, preserve_threshold=True)
            model.output_snn.calibrate_to_integer_scale(weight_cap=40.0)
            model.set_quantized(True, surrogate_k_qat=0.1)
            model.clamp_hardware_bounds()
            self.assertTrue(torch.all(model.hidden_snn.bias < 0))
            self.assertTrue(torch.all(-model.hidden_snn.bias < model.hidden_snn.threshold))

    def test_state_carry_vs_reset_after_two_histories(self):
        """Condition 2: same current input after two histories changes C output/potential, not B."""
        results = {}
        for hidden_do_not_save in (True, False):
            model = _make_m100_model(hidden_do_not_save=hidden_do_not_save, hidden_size=4, seed=42)
            with torch.no_grad():
                model.hidden_snn.weight.zero_()
                model.hidden_snn.weight[0, 0] = 10.0
                model.hidden_snn.bias.fill_(-1.0)
                model.hidden_snn.threshold.fill_(25.0)
                model.hidden_snn.negative_activation_threshold = 256

                model.output_snn.weight.zero_()
                model.output_snn.weight[0, 0] = 10.0  # direct line 0
                model.output_snn.weight[0, 108] = 20.0  # hidden neuron 0
                model.output_snn.bias.fill_(-25.0)
                model.output_snn.threshold.fill_(1.0)
            model.set_quantized(True)
            model.eval()

            spec = export_to_altai_spec(
                n_inputs=108,
                output_layer=model.output_snn,
                hidden_layer=model.hidden_snn,
                hidden_pop_name="hidden",
            )
            layers = altai_layers_from_spec(spec)

            # History 0: quiet at t=0,1; same current input at t=2 (line 0 = 1).
            seq_quiet = np.zeros((3, 108), dtype=np.uint8)
            seq_quiet[2, 0] = 1

            # History 1: active on line 0 at t=0,1; same current input at t=2 (line 0 = 1).
            seq_active = np.zeros((3, 108), dtype=np.uint8)
            seq_active[:, 0] = 1

            with torch.no_grad():
                # Check hidden potential just before t=2 (after prefix t=0..1).
                _, p_pre_quiet, _ = layers["hidden"](torch.from_numpy(seq_quiet[:2]).float().unsqueeze(0))
                _, p_pre_active, _ = layers["hidden"](torch.from_numpy(seq_active[:2]).float().unsqueeze(0))

                # Also verify full 3-step exact PyTorch output vs NumPy simulate_altai_network.
                pt_quiet, _ = forward_altai_layers(layers, seq_quiet)
                pt_active, _ = forward_altai_layers(layers, seq_active)

            np_quiet, _ = ah.simulate_altai_network(spec, seq_quiet)
            np_active, _ = ah.simulate_altai_network(spec, seq_active)
            np.testing.assert_array_equal(pt_quiet, np_quiet)
            np.testing.assert_array_equal(pt_active, np_active)

            results[hidden_do_not_save] = {
                "p_quiet": p_pre_quiet.squeeze(0).numpy().copy(),
                "p_active": p_pre_active.squeeze(0).numpy().copy(),
                "out_quiet_t2": np_quiet[2].copy(),
                "out_active_t2": np_active[2].copy(),
            }

        # Variant B (do_not_save=True): hidden resets and outputs match at t=2.
        np.testing.assert_array_equal(results[True]["out_quiet_t2"], results[True]["out_active_t2"])
        self.assertFalse(bool(results[True]["out_quiet_t2"][0]))
        self.assertFalse(bool(results[True]["out_active_t2"][0]))

        # Variant C (do_not_save=False): hidden potential differs (-1 vs +17) and output spike 0 flips (0 vs 1).
        self.assertFalse(np.array_equal(results[False]["p_quiet"], results[False]["p_active"]))
        self.assertEqual(float(results[False]["p_quiet"][0]), -1.0)
        self.assertEqual(float(results[False]["p_active"][0]), 17.0)
        self.assertFalse(bool(results[False]["out_quiet_t2"][0]))
        self.assertTrue(bool(results[False]["out_active_t2"][0]))

    def test_projection_delays_align_hidden_and_direct_to_same_minute(self):
        """Condition 2: direct skip and hidden->output arrive for the exact same forecasted minute."""
        for hidden_do_not_save in (True, False):
            model = _make_m100_model(hidden_do_not_save=hidden_do_not_save, hidden_size=4, seed=42)
            with torch.no_grad():
                model.hidden_snn.weight.zero_()
                model.hidden_snn.weight[0, 0] = 30.0
                model.hidden_snn.bias.fill_(-1.0)
                model.hidden_snn.threshold.fill_(20.0)
                model.hidden_snn.negative_activation_threshold = 256

                model.output_snn.weight.zero_()
                model.output_snn.weight[0, 1] = 10.0  # direct input line 1
                model.output_snn.weight[0, 108] = 10.0  # hidden neuron 0 (driven by line 0)
                model.output_snn.bias.fill_(-15.0)  # fires iff BOTH line 1 and hidden[0] arrive same tick
                model.output_snn.threshold.fill_(1.0)
            model.set_quantized(True)
            model.eval()

            spec = export_to_altai_spec(
                n_inputs=108,
                output_layer=model.output_snn,
                hidden_layer=model.hidden_snn,
                hidden_pop_name="hidden",
            )
            proj_by_name = {pr.name: pr for pr in spec.projections}
            self.assertEqual(proj_by_name["input_to_hidden"].delay, 1)
            self.assertEqual(proj_by_name["hidden_to_output"].delay, 1)
            self.assertEqual(proj_by_name["input_to_output"].delay, 2)
            self.assertEqual(spec.output_delay_ticks, 2)

            # t=0: only line 0; t=1: only line 1; t=2: both; t=3: neither.
            seq = np.zeros((4, 108), dtype=np.uint8)
            seq[0, 0] = 1
            seq[1, 1] = 1
            seq[2, 0] = 1
            seq[2, 1] = 1

            np_sp, _ = ah.simulate_altai_network(spec, seq)
            layers = altai_layers_from_spec(spec)
            pt_sp, _ = forward_altai_layers(layers, seq)

            np.testing.assert_array_equal(pt_sp, np_sp)
            expected_col0 = np.array([False, False, True, False])
            np.testing.assert_array_equal(np_sp[:, 0], expected_col0)

            # Also verify EndToEndHybridV2.forward_seq_state aligns the same way on direct vs hidden spikes.
            x_host = torch.from_numpy(seq).float().unsqueeze(0)
            with torch.no_grad():
                h_sp, _, _ = model.hidden_snn(x_host)
                o_sp, _, _ = model.output_snn(torch.cat([x_host, h_sp], dim=-1))
            np.testing.assert_array_equal(o_sp.squeeze(0)[:, 0].numpy().astype(bool), expected_col0)

    def test_chunked_segment_continuity_matches_unsplit_segment(self):
        """Condition 3: chunked execution with carried state matches full segment bit-for-bit."""
        model = _make_m100_model(hidden_do_not_save=False, hidden_size=8, seed=42)
        with torch.no_grad():
            model.hidden_snn.weight.copy_(torch.randint(-4, 5, model.hidden_snn.weight.shape).float())
            model.hidden_snn.bias.fill_(-3.0)
            model.hidden_snn.threshold.fill_(12.0)
            model.hidden_snn.negative_activation_threshold = 256
            model.output_snn.weight.copy_(torch.randint(-3, 4, model.output_snn.weight.shape).float())
            model.output_snn.bias.fill_(-6.0)
            model.output_snn.threshold.fill_(1.0)
        model.set_quantized(True)
        model.eval()

        spec = export_to_altai_spec(
            n_inputs=108,
            output_layer=model.output_snn,
            hidden_layer=model.hidden_snn,
            hidden_pop_name="hidden",
        )
        rng = np.random.default_rng(123)
        seq = (rng.random((25, 108)) < 0.25).astype(np.uint8)
        np_sp, _ = ah.simulate_altai_network(spec, seq)
        layers = altai_layers_from_spec(spec)

        pt_full, _ = forward_altai_layers(layers, seq)
        pt_chunked, _ = forward_altai_layers(layers, seq, chunk_size=7)
        np.testing.assert_array_equal(pt_full, np_sp)
        np.testing.assert_array_equal(pt_chunked, np_sp)

        # Verify EndToEndHybridV2.forward_seq_state chunking on window inputs as well.
        x_win = torch.randn(1, 25, 3, 5, 16)
        x_win[:, :, :, 3, :] = 1.0
        with torch.no_grad():
            sp_all, pred_all, _, st_all, _ = model.forward_seq_state(x_win)
            sp_parts = []
            pred_parts = []
            h_state = None
            for a, b in ((0, 7), (7, 19), (19, 25)):
                sp_c, pred_c, _, h_state, _ = model.forward_seq_state(x_win[:, a:b], hidden_state=h_state)
                sp_parts.append(sp_c)
                pred_parts.append(pred_c)
        self.assertTrue(torch.equal(torch.cat(sp_parts, dim=1), sp_all))
        self.assertTrue(torch.allclose(torch.cat(pred_parts, dim=1), pred_all))
        self.assertTrue(torch.equal(h_state, st_all))

    def test_sequence_chunking_respects_gaps_devices_and_masks_overlap(self):
        import tempfile
        from pathlib import Path
        import pyarrow as pa
        import pyarrow.parquet as pq
        from train_m100_hybrid_v2_hidden import (
            build_segment_inputs,
            build_sequence_chunks,
            calibrate_prefix_segments,
            load_segments_with_timestamps,
            paired_cluster_bootstrap_mae_diff,
        )

        # Device "a" has a gap after minute 1, and an internal NaN target at minute 4.
        # Device "b" is contiguous for 40 minutes (tests cal-v1 prefix calibration).
        ts_a = [f"2022-04-23T00:{m:02d}:00Z" for m in [0, 1, 3, 4, 5, 6, 7]]
        ts_b = [f"2022-04-23T00:{m:02d}:00Z" for m in range(40)]
        table = pa.table({
            "device_id": ["a"] * len(ts_a) + ["b"] * len(ts_b),
            "timestamp": ts_a + ts_b,
            "cpu_temp_c": [40.0] * len(ts_a) + [50.0 + (i % 3) for i in range(len(ts_b))],
            "cpu_util_pct": [20.0] * (len(ts_a) + len(ts_b)),
            "mem_used_pct": [30.0] * (len(ts_a) + len(ts_b)),
            "target_cpu_temp_c": [40.1, None, 40.2, None, 40.3, 40.4, None]
            + [50.5] * (len(ts_b) - 1) + [None],
        })
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.parquet"
            pq.write_table(table, p)
            segs = load_segments_with_timestamps(p)

        self.assertEqual([(s.device_id, len(s.values)) for s in segs], [("a", 2), ("a", 5), ("b", 40)])
        cal_segs, cal_base, _ = calibrate_prefix_segments(
            [s for s in segs if s.device_id == "b"], window_minutes=30, min_obs=15
        )
        self.assertIn("b", cal_base)
        self.assertEqual([(s.device_id, len(s.values)) for s in cal_segs], [("b", 10)])

        norm = (np.ones(3, np.float32), np.zeros(3, np.float32), np.ones(3, np.float32))
        items = build_segment_inputs(segs, {"a": 40.0, "b": 50.0}, norm, window=16)
        code = DeltaOutputCode([TARGET], [TEMP_THRESHOLDS]).fit_values(np.array([[0.1], [-0.1]]))
        x_ch, y_ch, _, m_ch = build_sequence_chunks(items, code, seq_len=4)
        # Valid pairs: seg a1 (1), seg a2 (3 of 4), seg b (39) => 43 valid pairs total.
        self.assertEqual(int(m_ch.sum().item()), 43)
        self.assertEqual(x_ch.shape[1], 4)
        self.assertEqual(y_ch.shape, m_ch.shape)

        # Verify paired bootstrap returns expected sign and finite bounds.
        y = np.zeros(20)
        p1 = np.full(20, 0.1)
        p2 = np.full(20, 0.5)
        ci = paired_cluster_bootstrap_mae_diff(y, p1, p2, np.repeat(np.arange(4), 5), n_boot=200, seed=1)
        self.assertAlmostEqual(ci["diff_mean"], -0.4)
        self.assertAlmostEqual(ci["ci_95_low"], -0.4)
        self.assertAlmostEqual(ci["ci_95_high"], -0.4)


if __name__ == "__main__":
    unittest.main()
