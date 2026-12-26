import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import altai_hardware as ah
import numpy as np
from evaluate_multitick import present
from run_specialist_wta import targets
from specialist_wta import calibrate, graph_spec, route, thresholds, tune


class SpecialistTests(unittest.TestCase):
    def test_select_node_contract_and_export(self):
        x = np.eye(5, 90, dtype=np.uint8)
        w = np.eye(90, dtype=np.int32)
        t = np.ones(90, dtype=np.int32)
        nodes = [(w[:, i : i + 20], t[i : i + 20], 1, {"epoch": 1}) for i in [50, 70]]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("specialist_wta.features", return_value=(x, np.arange(5))),
            patch("specialist_wta.frozen", return_value=(w[:, :50], t[:50])),
            patch("specialist_wta.select_node", side_effect=nodes),
            patch("specialist_wta.read", return_value={"selected_epoch": 1}),
        ):
            _, _, b, u, _ = calibrate(Path(tmp), "f40/seed0")
            np.testing.assert_array_equal(b, w[:, 50:])
            np.testing.assert_array_equal(u, t[50:])
            spec = ah.load_altai_spec(Path(tmp) / "specialist.npz")
            self.assertEqual(spec.output_delay_ticks, 5)

    def test_training_populations(self):
        (keep_a, y_a), (keep_b, y_b) = targets(np.arange(5))
        np.testing.assert_array_equal(keep_a, [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(y_a[keep_a], [0, 1])
        self.assertTrue(keep_b.all())
        np.testing.assert_array_equal(y_b, [0, 0, 0, 0, 1])

    def test_scope_and_non_cascading_veto(self):
        v = np.eye(5, dtype=int) * 4
        v[4, 2:4] = 3
        diff = np.array([[4, -3], [3, -3], [1, -10], [0, -10], [10, -5]])
        np.testing.assert_array_equal(route(v, diff, [1, 0, 1]), [0, 1, 3, 2, 2])
        np.testing.assert_array_equal(route(v, diff, [2, 1, 6]), np.arange(5))

    def test_calibration_keeps_baseline_on_ties(self):
        v = np.eye(5, dtype=int)
        d = np.zeros((5, 2), dtype=int)
        widths, gates, score = tune(v, d, [1, 1], np.arange(5))
        self.assertEqual(widths, (None, None))
        np.testing.assert_array_equal(gates, [101, 101, 101])
        self.assertEqual(score, 1)

    def test_confidence_band(self):
        gates = thresholds([3, -5], [2, 1])
        np.testing.assert_array_equal(gates, [5, 0, 7])
        v = np.eye(5, dtype=int)[[2, 2, 3, 3, 4, 4]]
        d = np.array([[5, 0], [4, 0], [0, 0], [1, 0], [0, -6], [0, -7]])
        np.testing.assert_array_equal(route(v, d, gates), [3, 2, 2, 3, 4, 0])

    def test_spiking_paths(self):
        # A unit weight passes one spike per tick for each active input.
        x = np.zeros((10, 90), np.uint8)
        x[np.arange(1, 10), [10, 20, 30, 40, 40, 40, 20, 30, 40]] = 1
        x[[2, 4, 7], 60] = 1
        x[[3, 5, 8], 50] = 1
        x[[4, 5, 6], 70] = 1
        x[4, [41, 21, 31]] = 1
        x[5, [41, 31]] = 1
        x[9, 80] = 1
        v = x[:, :50].reshape(-1, 5, 10).sum(2, dtype=int) * 10
        m = x[:, 50:].reshape(-1, 2, 2, 10).sum(3, dtype=int) * 10
        diff = m[:, :, 1] - m[:, :, 0]
        for gates in ([1, 1, 1], [101, 101, 101], [-1, 2, 0]):
            graph = graph_spec(np.eye(90, dtype=int), np.ones(90, dtype=int), gates)
            raw, _ = ah.simulate_altai_network(graph, present(x, graph.n_inputs, 10))
            out = raw.reshape(-1, 11, 5)[:, 9]
            np.testing.assert_array_equal(out.sum(1), np.ones(len(x)))
            np.testing.assert_array_equal(out.argmax(1), route(v, diff, gates))
