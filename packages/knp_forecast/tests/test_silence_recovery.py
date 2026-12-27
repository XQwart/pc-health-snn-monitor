import unittest
from unittest.mock import patch

import numpy as np
from altai_hardware import simulate_altai_network
from hybrid10 import TICKS, present
from silence_recovery import OFF, graph_spec, route, tune


class SilenceTests(unittest.TestCase):
    def test_graph(self):
        # A silent winner, active zero, tie and nonzero winners in one stream.
        w = np.repeat(np.eye(7, dtype=np.int32), 10, axis=1)
        x = np.eye(7, dtype=np.uint8)
        x[:5, 6] = 1
        x[1, 0] = 1
        x = np.vstack([x, np.zeros(7, dtype=np.uint8), x[6]])
        for gate in (100, OFF, 0):
            graph = graph_spec(w, np.ones(70, dtype=np.int32), gate)
            out, _ = simulate_altai_network(graph, present(x, graph.n_inputs, TICKS))
            selected = out.reshape(-1, TICKS + 1, 5)[:, TICKS - 1]
            np.testing.assert_array_equal(selected.sum(1), np.ones(len(x)))
            expected = route(x[:, :5], 100 * (x[:, 6].astype(int) - x[:, 5]), gate)
            np.testing.assert_array_equal(selected.argmax(1), expected)
            self.assertEqual(
                expected.tolist(),
                [
                    0,
                    0,
                    2,
                    3,
                    4,
                    0,
                    4 if gate <= 100 else 0,
                    4 if gate == 0 else 0,
                    4 if gate <= 100 else 0,
                ],
            )

    @patch("silence_recovery.quantized")
    def test_calibration_budget_and_disable(self, weights):
        weights.return_value = np.repeat(np.eye(2, dtype=np.int32), 10, axis=1)
        x = np.zeros((1000, 2), dtype=np.uint8)
        x[:3, 1] = 1
        y = np.zeros(len(x), dtype=int)
        v = np.zeros((len(x), 5), dtype=int)
        y[0] = 4
        self.assertEqual(tune(None, x, y, v)[-1], OFF)
        y[1] = 4
        self.assertLess(tune(None, x, y, v)[-1], OFF)
        y[:] = 0
        self.assertEqual(tune(None, x, y, v)[-1], OFF)
