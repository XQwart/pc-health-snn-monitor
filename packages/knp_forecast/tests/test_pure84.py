import unittest

import numpy as np
import torch
from pure84 import grouped_masks, make_codes, ordered_batches
from train_torch_altai import PureAltAINetV2


class Pure84Test(unittest.TestCase):
    metrics = ("ambient", "dimm0_temp", "gpu1_core_temp", "p0_power", "p1_power", "total_power")

    def codes(self, variant):
        steps = np.array([1, 1, 2, 2, 2, 2, 2, 3, 5, 6], dtype=float)
        segment = {name: np.r_[0, steps.cumsum()] for name in self.metrics}
        deltas = np.column_stack([np.diff(segment[name]) for name in self.metrics])
        return make_codes(segment, self.metrics, deltas, variant)

    def test_input_change_preserves_original_targets_until_revised(self):
        base, original = self.codes("grouped")
        sensitive, fixed = self.codes("sensitive")
        revised, updated = self.codes("revised")
        self.assertEqual(original.to_dict(), fixed.to_dict())
        self.assertEqual(sensitive.to_dict(), revised.to_dict())
        self.assertEqual(base.codes[0].delta_thresholds[0], 2)
        self.assertEqual(sensitive.codes[0].delta_thresholds[0], 1)
        self.assertEqual(updated.thresholds[0], sensitive.codes[0].delta_thresholds)
        self.assertIsNotNone(updated.values)

    def test_groups_read_only_their_deltas_and_reach_every_output(self):
        encoder, code = self.codes("sensitive")
        hidden, output, _ = grouped_masks(encoder, code)
        offset = 0
        for i, metric in enumerate(encoder.codes):
            expected = np.zeros(encoder.n_inputs, dtype=bool)
            expected[offset + len(metric.centers) : offset + metric.size] = True
            for row in hidden[24 + i * 8 : 24 + (i + 1) * 8]:
                np.testing.assert_array_equal(row, expected)
            rows = output[code.metric_of_output() == i]
            self.assertTrue(rows[:, -48:].all())
            self.assertTrue((rows.sum(axis=1) == metric.size + 4 + 48).all())
            offset += metric.size

    def test_ordered_batches(self):
        batches = list(ordered_batches(10, 52, 4, 3))
        self.assertEqual(batches, [[10, 26, 38], [14, 30, 42], [18, 34, 46], [22]])
        self.assertEqual(list(ordered_batches(0, 7, 4, 3)), [[0]])
        self.assertEqual(list(ordered_batches(0, 3, 4, 3)), [])
        with self.assertRaises(ValueError):
            list(ordered_batches(0, 10, 0, 3))

    def test_direct_control_and_detached_state(self):
        encoder, code = self.codes("grouped")
        deltas = np.ones((10, len(self.metrics)))
        model = PureAltAINetV2(encoder, code, deltas, grouped=True, direct=True)
        control = PureAltAINetV2(encoder, code, deltas, direct=True)
        torch.testing.assert_close(model.peer_mask_o[:, :-48], control.peer_mask_o)
        self.assertTrue(model.peer_mask_o[:, -48:].all())
        x = torch.zeros(2, 12, encoder.n_inputs)
        x[:, ::2, len(encoder.codes[0].centers)] = 1
        _, _, _, full = model(x)
        _, _, _, first = model(x[:, :5])
        self.assertFalse(first["final_state"].requires_grad)
        _, _, _, second = model(x[:, 5:], state=first["final_state"])
        torch.testing.assert_close(full["final_state"], second["final_state"])

    def test_recurrent_delay_and_export(self):
        import altai_hardware as ah
        from torch_altai import (
            AltAILIFLayer, altai_layers_from_spec, export_to_altai_spec, forward_altai_layers,
        )

        hidden = AltAILIFLayer(3, 2, threshold=1, leak_rev=False, recurrent=True, pre_idle_ticks=1)
        output = AltAILIFLayer(3, 2, threshold=1, leak_rev=False, do_not_save=True)
        with torch.no_grad():
            hidden.weight.copy_(torch.tensor([[1., 0, 1], [0., 1, 0]]))
            output.weight.copy_(torch.tensor([[0., 1, 0], [0., 0, 1]]))
        x = torch.tensor([[[0.], [1.], [0.], [0.], [0.], [0.]]])
        expected = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
        first, state, _ = hidden(x[:, :2])
        second, _, _ = hidden(x[:, 2:], state.detach())
        np.testing.assert_array_equal(torch.cat((first, second), 1)[0].detach().numpy(), expected)
        second[0, 0, 1].backward()
        self.assertNotEqual(hidden.weight.grad[1, 1].item(), 0)
        spec = export_to_altai_spec(n_inputs=1, hidden_layer=hidden, output_layer=output)
        inputs = x[0].numpy()
        np.testing.assert_array_equal(ah.simulate_altai_network(spec, inputs)[0], expected)
        for size in (None, 1, 2, 5):
            result, _ = forward_altai_layers(altai_layers_from_spec(spec), inputs, chunk_size=size)
            np.testing.assert_array_equal(result, expected)

    def test_local_recurrent_mask(self):
        encoder, code = self.codes("revised")
        deltas = np.ones((10, len(self.metrics)))
        control = PureAltAINetV2(encoder, code, deltas)
        model = PureAltAINetV2(encoder, code, deltas, recurrent=True)
        torch.testing.assert_close(model.output.connectivity_mask, control.output.connectivity_mask)
        mask = model.leaky.connectivity_mask
        torch.testing.assert_close(mask[:, :encoder.n_inputs], control.leaky.connectivity_mask)
        post, pre = mask[:, encoder.n_inputs:].nonzero(as_tuple=True)
        self.assertEqual(len(post), 12 * len(self.metrics))
        self.assertTrue((post != pre).all())
        torch.testing.assert_close(post % len(self.metrics), pre % len(self.metrics))

    def test_idle_spike_survives_subtractive_reset(self):
        from torch_altai import AltAILIFLayer

        layer = AltAILIFLayer(
            2, 1, threshold=1, leak_rev=False, bias_init=1, recurrent=True,
            is_diff=True, is_reset=False, pre_idle_ticks=1,
        )
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0., -3.]]))
        for mode in (True, False):
            layer.train(mode)
            spikes, _, _ = layer(torch.zeros(1, 4, 1))
            torch.testing.assert_close(spikes.flatten(), torch.tensor([0., 0., 0., 1.]))

    def test_adaptive_output(self):
        from dataclasses import replace
        import altai_hardware as ah
        from adaptive_output import adapt_output
        from torch_altai import (
            AltAILIFLayer, altai_layers_from_spec, export_to_altai_spec, forward_altai_layers,
        )

        hidden = AltAILIFLayer(1, 1, threshold=1, leak_rev=False, pre_idle_ticks=1)
        output = AltAILIFLayer(2, 1, threshold=1, leak_rev=False, do_not_save=True)
        with torch.no_grad():
            hidden.weight.fill_(1)
            output.weight.copy_(torch.tensor([[0., 1.]]))
        base = export_to_altai_spec(n_inputs=1, hidden_layer=hidden, output_layer=output)
        x = np.array([1, 1, 1, 1, 0, 1, 0], dtype=np.uint8)[:, None]
        expected = np.array([1, 0, 1, 0, 0, 1, 0])[:, None]
        spec = adapt_output(base, 4)
        np.testing.assert_array_equal(ah.simulate_altai_network(base, x)[0], x)
        np.testing.assert_array_equal(ah.simulate_altai_network(spec, x)[0], expected)
        for size in (None, 1, 3):
            result, _ = forward_altai_layers(altai_layers_from_spec(spec), x, chunk_size=size)
            np.testing.assert_array_equal(result, expected)
        with self.assertRaises(ValueError):
            adapt_output(spec, 1)
        with self.assertRaises(ValueError):
            adapt_output(base, 0)
        bad = replace(spec.projections[-1], delay=2)
        with self.assertRaises(ValueError):
            altai_layers_from_spec(replace(spec, projections=[*base.projections, bad]))
        with self.assertRaises(ValueError):
            adapt_output(replace(base, projections=[replace(base.projections[0], delay=2)]), 1)
        active = replace(base.population(base.output_pop), potential_leak=np.array([1]))
        with self.assertRaises(ValueError):
            adapt_output(replace(base, populations=[base.population("leaky"), active]), 1)

    def test_six_neurons_preserve_connections_and_add_slow_pair(self):
        encoder, code = self.codes("revised")
        count = len(encoder.codes)
        deltas = np.ones((10, count))
        control = PureAltAINetV2(encoder, code, deltas, n_hidden_per_metric=4)
        model = PureAltAINetV2(encoder, code, deltas, n_hidden_per_metric=6)
        n_input = encoder.n_inputs
        old_hidden = 4 * count
        torch.testing.assert_close(model.leaky.connectivity_mask[:old_hidden], control.leaky.connectivity_mask)
        torch.testing.assert_close(
            model.output.connectivity_mask[:, :n_input + old_hidden],
            control.output.connectivity_mask,
        )
        output_metric = torch.as_tensor(code.metric_of_output())
        new_metric = torch.arange(count).repeat(2)
        torch.testing.assert_close(
            model.output.connectivity_mask[:, n_input + old_hidden:],
            output_metric[:, None] == new_metric[None, :],
        )
        torch.testing.assert_close(model.leaky.weight[:old_hidden], control.leaky.weight)
        torch.testing.assert_close(model.leaky.bias[:old_hidden], control.leaky.bias)
        torch.testing.assert_close(model.leaky.threshold[:old_hidden], control.leaky.threshold)
        torch.testing.assert_close(model.leaky.weight[old_hidden:], control.leaky.weight[:2 * count])
        torch.testing.assert_close(model.leaky.bias[old_hidden:], torch.full((2 * count,), -0.05))
        torch.testing.assert_close(model.leaky.threshold[old_hidden:], torch.full((2 * count,), 2.0))

    def test_select_peers_predictive_and_random(self):
        from pure84 import select_peers

        # The second output of metric 0 is driven by metric 1's delta channel.
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, size=(1000, 8))
        targets = np.column_stack((rng.integers(0, 2, 1000), 1 - x[:, 2],
                                   x[:, 4], x[:, 0]))
        in_metric = np.repeat(np.arange(4), 2)
        is_delta = np.tile([True, False], 4)
        out_metric = np.array([0, 0, 1, 2])
        args = (x, targets, in_metric, is_delta, out_metric)
        result = select_peers(*args, k=1, method="predictive", seed=1)
        self.assertEqual(result.shape, (4, 8))
        self.assertEqual(result.dtype, np.bool_)
        self.assertTrue(result[0, 2] and result[1, 2])
        self.assertTrue(result[2, 4] and result[3, 0])
        np.testing.assert_array_equal(result.sum(axis=1), np.ones(4))
        for row, metric in zip(result, out_metric):
            self.assertFalse(row[~is_delta].any())
            self.assertFalse(row[in_metric == metric].any())
        random_a = select_peers(*args, k=2, method="random", seed=42)
        random_b = select_peers(*args, k=2, method="random", seed=42)
        np.testing.assert_array_equal(random_a, random_b)
        np.testing.assert_array_equal(random_a[0], random_a[1])
        np.testing.assert_array_equal(random_a.sum(axis=1), np.full(4, 2))
        for row, metric in zip(random_a, out_metric):
            self.assertFalse(row[~is_delta].any())
            self.assertFalse(row[in_metric == metric].any())
        for invalid in (-1, 4):
            with self.assertRaises(ValueError):
                select_peers(*args, k=invalid, method="predictive", seed=1)

    def test_selected_peers_preserve_own_and_hidden_paths(self):
        from pure84 import select_peers
        from train_torch_altai import _metric_input_info

        encoder, code = self.codes("revised")
        deltas = np.ones((10, len(self.metrics)))
        in_metric, is_delta, _ = _metric_input_info(encoder)
        inputs = np.zeros((len(deltas), encoder.n_inputs), dtype=np.uint8)
        selected = select_peers(inputs, code.targets(deltas), in_metric, is_delta,
                                code.metric_of_output(), 2, "predictive", 0)
        control = PureAltAINetV2(encoder, code, deltas)
        model = PureAltAINetV2(encoder, code, deltas, selected_peers=selected)
        torch.testing.assert_close(control.leaky.connectivity_mask, model.leaky.connectivity_mask)
        torch.testing.assert_close(control.own_mask_o, model.own_mask_o)
        np.testing.assert_array_equal(model.peer_mask_o[:, :encoder.n_inputs].numpy(), selected)
        self.assertFalse(model.peer_mask_o[:, encoder.n_inputs:].any())
        with self.assertRaises(ValueError):
            PureAltAINetV2(encoder, code, deltas, selected_peers=~selected)
