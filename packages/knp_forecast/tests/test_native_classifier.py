import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from native_classifier import (
    DEFAULT_BACKEND,
    DEFAULT_NATIVE_RUNNER,
    FixedMemory,
    TargetDefinition,
    build_fixed_hidden,
    build_fixed_memory,
    build_teacher_stream,
    class_counts,
    compute_metrics,
    default_cpu_temperature_metrics,
    make_target,
    predict_bits_from_potential,
    load_revised_carry_memory,
    run_stage0_probe,
    select_direct_skip_inputs,
    select_thresholds,
)
from export_native_altai import quantize_head_weights, select_quantized_thresholds
from telemetry_encoder import MetricCode, TelemetryEncoder


class NativeClassifierTest(unittest.TestCase):
    def test_cpu_temperature_and_ordinal_target(self):
        metrics = ("gpu0_core_temp", "p0_core0_temp", "p1_core0_temp")
        self.assertEqual(
            default_cpu_temperature_metrics(metrics),
            ("p0_core0_temp", "p1_core0_temp"),
        )
        values = np.array(
            [
                [99.0, 70.0, 72.0],
                [99.0, 71.0, 73.0],  # +1 -> class 1
                [99.0, 72.5, 74.5],  # +1.5 -> class 2 boundary
                [99.0, 76.0, 78.0],  # +3.5 -> class 3
                [99.0, 83.0, 85.0],  # +7 -> class 4
            ]
        )
        definition = TargetDefinition(("p0_core0_temp", "p1_core0_temp"))
        temperature, classes, bits = make_target(values, metrics, definition)
        np.testing.assert_allclose(temperature, [71.0, 72.0, 73.5, 77.0, 84.0])
        np.testing.assert_array_equal(classes, [1, 2, 3, 4])
        np.testing.assert_array_equal(
            bits,
            [
                [1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
        )

    def test_teacher_stream_and_counts(self):
        classes = np.array([0, 1, 2, 3, 4, 4], dtype=np.int64)
        teacher = build_teacher_stream(classes, length=2)
        self.assertEqual(teacher.shape, (6, 2, 4))
        np.testing.assert_array_equal(teacher[0], np.zeros((2, 4), dtype=np.uint8))
        self.assertFalse(teacher[0, 0].any())
        np.testing.assert_array_equal(teacher[3, 1], [1, 1, 1, 0])
        np.testing.assert_array_equal(teacher[4, 1], [1, 1, 1, 1])
        self.assertEqual(class_counts(classes), {"0": 1, "1": 1, "2": 1, "3": 1, "4": 2})

    def test_fixed_memory_is_deterministic_and_uses_only_own_deltas(self):
        metric = MetricCode("temp", (10.0, 20.0), (0.2, 0.5))
        encoder = TelemetryEncoder([metric])
        self.assertEqual(encoder.n_inputs, 6)  # 2 levels + 2 up + 2 down
        memory = build_fixed_memory(encoder)
        self.assertIsInstance(memory, FixedMemory)
        self.assertEqual(memory.n_memory, 4)
        np.testing.assert_array_equal(memory.thresholds, np.ones(4, dtype=np.int32))
        np.testing.assert_array_equal(memory.leaks, np.full(4, -1, dtype=np.int32))
        delta_lines = set(range(2, 6))
        self.assertTrue(set(memory.pre.tolist()).issubset(delta_lines))
        self.assertTrue(np.all(memory.weight != 0))
        self.assertTrue(np.all(memory.post >= 0) and np.all(memory.post < 4))
        second = build_fixed_memory(encoder)
        np.testing.assert_array_equal(memory.pre, second.pre)
        np.testing.assert_array_equal(memory.weight, second.weight)

    def test_ordinal_metrics_invalid_code_and_zero_baseline(self):
        target_bits = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        target_classes = target_bits.sum(axis=1)
        # 0100 is an invalid ordinal code; 1111 is class 4.
        spikes = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        metrics = compute_metrics(spikes, target_bits, target_classes)
        self.assertAlmostEqual(metrics["invalid_code_share"], 1.0 / 3.0)
        self.assertEqual(metrics["n_samples"], 3)
        self.assertAlmostEqual(metrics["class_accuracy"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["zero_baseline"]["class_accuracy"], 1.0 / 3.0)
        self.assertGreater(metrics["macro_f1"], 0.0)

    def test_integer_threshold_selection_and_prediction(self):
        potentials = np.array(
            [
                [0.2, 0.1],
                [1.2, 0.3],
                [2.8, 1.5],
                [4.0, 3.0],
            ],
            dtype=np.float64,
        )
        bits = np.array([[0, 0], [1, 0], [1, 1], [1, 1]], dtype=np.uint8)
        thresholds = select_thresholds(potentials, bits, n_outputs=2)
        self.assertEqual(thresholds.dtype, np.int32)
        self.assertTrue(np.all(thresholds >= 1))
        pred = predict_bits_from_potential(potentials, thresholds)
        self.assertEqual(pred.shape, bits.shape)
        self.assertEqual(compute_metrics(pred[:, :1], bits[:, :1], bits[:, 0])["accuracy"], 1.0)
        penalized = select_thresholds(
            potentials, bits, n_outputs=2, invalid_code_penalty=2.0
        )
        self.assertEqual(penalized.shape, (2,))
        self.assertTrue(np.all(penalized >= 1))
        with self.assertRaises(ValueError):
            select_thresholds(potentials, bits, invalid_code_penalty=-1.0)
        binary_threshold = select_thresholds(potentials[:, :1], bits[:, :1])
        self.assertEqual(binary_threshold.shape, (1,))
        self.assertEqual(
            compute_metrics(
                predict_bits_from_potential(potentials[:, :1], binary_threshold),
                bits[:, :1],
                bits[:, 0],
            )["f1"],
            1.0,
        )

    def test_fixed_hidden_builder_is_deterministic_and_sparse(self):
        metric = MetricCode("temp", (10.0, 20.0), (0.2, 0.5))
        encoder = TelemetryEncoder([metric])
        memory = build_fixed_memory(encoder)
        hidden = build_fixed_hidden(memory, n_hidden=8, fanin=2, threshold=2, seed=7)
        self.assertEqual(hidden.n_hidden, 8)
        self.assertEqual(hidden.pre.shape, (16,))
        self.assertEqual(hidden.post.shape, (16,))
        self.assertTrue(np.all(hidden.weight == 1.0))
        self.assertTrue(np.all(hidden.thresholds == 2))
        self.assertTrue(np.all((hidden.pre >= 0) & (hidden.pre < memory.n_memory)))
        self.assertEqual(np.bincount(hidden.post, minlength=8).tolist(), [2] * 8)
        second = build_fixed_hidden(memory, n_hidden=8, fanin=2, threshold=2, seed=7)
        np.testing.assert_array_equal(hidden.pre, second.pre)
        np.testing.assert_array_equal(hidden.post, second.post)

    def test_head_quantization_satisfies_altai_constraints(self):
        rng = np.random.default_rng(3)
        weights = rng.normal(0.0, 0.2, size=(64, 4)).astype(np.float32)
        quantized, meta = quantize_head_weights(weights, target_max=64, max_unique=4)
        self.assertEqual(quantized.shape, weights.shape)
        self.assertEqual(quantized.dtype, np.int32)
        self.assertTrue(np.all(quantized != 0))
        self.assertTrue(np.all(np.abs(quantized) <= 64))
        for j in range(4):
            self.assertLessEqual(np.unique(np.abs(quantized[:, j])).size, 4)
        self.assertEqual(meta["target_max_abs_weight"], 64)
        potentials = rng.integers(0, 100, size=(50, 4)).astype(np.float64)
        bits = (potentials >= np.median(potentials, axis=0)).astype(np.uint8)
        thresholds = select_quantized_thresholds(potentials, bits, invalid_penalty=1.0)
        self.assertEqual(thresholds.shape, (4,))
        self.assertEqual(thresholds.dtype, np.int32)
        self.assertTrue(np.all(thresholds >= 1))

    def test_direct_skip_selection_respects_fanin_and_uses_fit_only(self):
        rng = np.random.default_rng(0)
        x = rng.integers(0, 2, size=(200, 12), dtype=np.uint8)
        bits = np.column_stack(
            [
                x[:, 3],
                x[:, 5],
                (x[:, 3] & x[:, 7]),
                (x[:, 3] | x[:, 8]),
            ]
        ).astype(np.uint8)
        selected = select_direct_skip_inputs(x, bits, fanin=3)
        self.assertEqual(selected["fanin"], 3)
        self.assertEqual(selected["pre"].shape, (12,))
        self.assertEqual(selected["post"].shape, (12,))
        self.assertEqual(selected["selection"], "fit_only_abs_pearson_correlation_top_k")
        for j in range(4):
            rows = selected["pre"][selected["post"] == j]
            self.assertEqual(rows.size, 3)
            self.assertEqual(len(np.unique(rows)), 3)
            self.assertTrue(np.all((rows >= 0) & (rows < 12)))
        self.assertIn(3, selected["pre"][selected["post"] == 0].tolist())
        self.assertIn(5, selected["pre"][selected["post"] == 1].tolist())
        disabled = select_direct_skip_inputs(x, bits, fanin=0)
        self.assertEqual(len(disabled["pre"]), 0)
        self.assertEqual(disabled["selection"], "disabled")

    def test_revised_carry_memory_loader_and_encoder_guard(self):
        metric = MetricCode("temp", (10.0, 20.0), (0.2, 0.5))
        encoder = TelemetryEncoder([metric])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            spec_path = tmp_path / "altai_spec.npz"
            meta = {
                "populations": [
                    {
                        "name": "leaky",
                        "n_neurons": 4,
                        "negative_activation_threshold": 1415,
                        "do_not_save": False,
                    }
                ],
                "projections": [{"name": "input_to_leaky", "src_pop": "input", "dst_pop": "leaky", "delay": 1}],
            }
            np.savez(
                spec_path,
                meta_json=np.array(json.dumps(meta)),
                pop_0_thr=np.array([10, 20, 30, 40], dtype=np.int32),
                pop_0_leak=np.array([-1, -2, -3, -4], dtype=np.int32),
                proj_0_pre=np.array([2, 3, 4, 5], dtype=np.int32),
                proj_0_post=np.array([0, 1, 2, 3], dtype=np.int32),
                proj_0_weight=np.array([1, -2, 3, -4], dtype=np.float32),
            )
            memory, meta_out = load_revised_carry_memory(encoder, spec_path)
            self.assertEqual(memory.n_memory, 4)
            self.assertEqual(memory.weight.tolist(), [1.0, -2.0, 3.0, -4.0])
            self.assertEqual(meta_out["source"], "revised_carry_export")
            self.assertEqual(meta_out["negative_activation_threshold"], 1415)
            ref_encoder = tmp_path / "encoder.json"
            ref_encoder.write_text(json.dumps({"wrong": "encoder"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_revised_carry_memory(encoder, spec_path, reference_encoder_path=ref_encoder)

    @unittest.skipUnless(
        DEFAULT_BACKEND.is_file() and DEFAULT_NATIVE_RUNNER.is_file(),
        "native KNP runtime/runner not built in this environment",
    )
    def test_stage0_probe_runs_on_knp_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_stage0_probe(tmp)
            self.assertTrue(report["ok"], report)
            self.assertTrue(report["backend_loaded"])
            self.assertTrue(report["plasticity_supported"])
            self.assertTrue(report["checks"]["weight_changed"])
            self.assertTrue(report["checks"]["teacher_channel_effect"])
            self.assertTrue(report["checks"]["plasticity_frozen"])
            self.assertTrue(report["checks"]["save_load_weights"])
            self.assertTrue((Path(tmp) / "stage0_report.json").is_file())
            self.assertTrue(json.loads((Path(tmp) / "stage0_report.json").read_text())["ok"])


if __name__ == "__main__":
    unittest.main()
