"""Тесты эквивалентности PyTorch HAT-слоёв «Алтай-2» (Stage 1) с NumPy-эмулятором и KNP 2.0."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import altai_hardware as ah  # noqa: E402
from forecast_data import encode_split, load_split  # noqa: E402
from hybrid_model import build_hybrid_inputs, load_hybrid_bundle  # noqa: E402
from output_code import DeltaOutputCode  # noqa: E402
from telemetry_encoder import TelemetryEncoder  # noqa: E402
from torch_altai import (  # noqa: E402
    AltAILIFLayer,
    AltAIWeight4QuantSTE,
    SurrogateSpike,
    altai_layers_from_spec,
    export_to_altai_spec,
    forward_altai_layers,
)
from torch_losses import NormalizedMAELoss, ZeroAnchorSpikeDecoder, potential_range_loss  # noqa: E402


def _has_knp() -> bool:
    if not os.environ.get("KNP_CPU_BACKEND"):
        return False
    try:
        import knp  # noqa: F401
        return True
    except ImportError:
        return False


def _run_knp_via_env_or_subprocess(spec: ah.AltAINetworkSpec, input_spikes: np.ndarray, tag: str) -> np.ndarray | None:
    if _has_knp():
        return ah.run_knp_altai_network(spec, input_spikes)

    knp_py = REPO_ROOT / ".venv-knp" / "bin" / "python"
    backend = os.environ.get("KNP_CPU_BACKEND", "")
    if not backend or not knp_py.exists() or not Path(backend).exists():
        return None

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        spec_path = tmp_dir / f"{tag}_spec.npz"
        in_path = tmp_dir / f"{tag}_in.npy"
        out_path = tmp_dir / f"{tag}_out.npy"
        ah.save_altai_spec(spec, spec_path)
        np.save(in_path, np.asarray(input_spikes, dtype=np.uint8))

        cmd = [
            str(knp_py),
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(SRC)!r}); "
                "import numpy as np, altai_hardware as ah; "
                f"spec = ah.load_altai_spec({str(spec_path)!r}); "
                f"inp = np.load({str(in_path)!r}); "
                f"out = ah.run_knp_altai_network(spec, inp, {backend!r}); "
                f"np.save({str(out_path)!r}, out)"
            ),
        ]
        env = dict(os.environ)
        env["KNP_CPU_BACKEND"] = backend
        parts = [str(Path(backend).resolve().parent)]
        if env.get("LD_LIBRARY_PATH"):
            parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(parts)

        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"KNP check failed ({tag}):\n{res.stderr}\n{res.stdout}")
        return np.load(out_path)


class TorchAltaiEquivalenceTests(unittest.TestCase):
    def test_quant_ste_and_surrogate_and_losses(self) -> None:
        torch.manual_seed(0)
        mask = torch.randint(0, 2, (16, 48), dtype=torch.bool)
        w = (torch.randn(16, 48) * 30.0).requires_grad_(True)
        wq = AltAIWeight4QuantSTE.apply(w, mask, 4, 255)
        self.assertTrue(torch.all(wq == torch.round(wq)))
        self.assertTrue(torch.all(wq.abs() <= 255))
        self.assertTrue(torch.all(wq[~mask] == 0))
        for j in range(16):
            uniq = torch.unique(wq[j].abs())
            uniq_nz = uniq[uniq > 0]
            self.assertLessEqual(uniq_nz.numel(), 4)

        wq2 = AltAIWeight4QuantSTE.apply(wq.detach(), mask, 4, 255)
        self.assertTrue(torch.equal(wq2, wq.detach()))

        loss_w = (wq**2).sum()
        loss_w.backward()
        self.assertIsNotNone(w.grad)
        self.assertTrue(torch.all(w.grad[~mask] == 0))

        u = torch.tensor([-1.5, 0.0, 2.0], requires_grad=True)
        sp = SurrogateSpike.apply(u, 2.0)
        self.assertTrue(torch.equal(sp.detach(), torch.tensor([0.0, 1.0, 1.0])))
        sp.sum().backward()
        expected_grad = 1.0 / (1.0 + 2.0 * u.detach().abs()) ** 2
        self.assertTrue(torch.allclose(u.grad, expected_grad, atol=1e-6))

        dec = ZeroAnchorSpikeDecoder(3, [2, 2, 2], init_weights=np.array([1.0, 2.0, -1.0, -2.0, 0.5, -0.5]))
        zero_sp = torch.zeros(4, 6)
        self.assertTrue(torch.all(dec(zero_sp) == 0.0))
        mae_loss = NormalizedMAELoss(torch.tensor([1.0, 2.0, 0.5]))
        val_loss = mae_loss(torch.tensor([[1.0, 0.0, 0.5]]), torch.tensor([[0.0, 2.0, 0.5]]))
        self.assertLess(abs(float(val_loss.item()) - (1.0 / 1.0 + 2.0 / 2.0 + 0.0 / 0.5) / 3.0), 1e-5)
        p_loss = potential_range_loss({"max_abs_tensor": torch.tensor(29000.0)}, safe_limit=28000.0)
        self.assertLess(abs(float(p_loss.item()) - 1.0), 1e-6)

    def test_roundtrip_2layer_export_equivalence(self) -> None:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        h_lay = AltAILIFLayer(32, 16, threshold=18.0, leak_rev=True, do_not_save=False, delay=1, quantize_weights=True, bias_init=-3.0)
        o_lay = AltAILIFLayer(48, 8, threshold=1.0, leak_rev=False, do_not_save=True, delay=1, quantize_weights=True, bias_init=-20.0)
        with torch.no_grad():
            h_lay.weight.copy_(torch.randint(-20, 21, (16, 32), dtype=torch.float32))
            o_lay.weight.copy_(torch.randint(-15, 16, (8, 48), dtype=torch.float32))
        h_lay.eval()
        o_lay.eval()
        rt_spec = export_to_altai_spec(n_inputs=32, output_layer=o_lay, hidden_layer=h_lay)
        rt_audit = ah.audit_altai_network(rt_spec)
        self.assertTrue(rt_audit["within_8bit_weights"])
        self.assertTrue(rt_audit["within_4_unique_weights"])
        rt_in = (rng.random((120, 32)) < 0.25).astype(np.uint8)
        with torch.no_grad():
            xt = torch.from_numpy(rt_in.astype(np.float32)).unsqueeze(0)
            h_sp, _, _ = h_lay(xt)
            pt_rt, _, _ = o_lay(torch.cat([xt, h_sp], dim=-1))
        pt_rt_np = pt_rt.squeeze(0).numpy().astype(np.bool_)
        np_rt, _ = ah.simulate_altai_network(rt_spec, rt_in)
        self.assertEqual(np.count_nonzero(pt_rt_np != np_rt), 0)
        knp_rt = _run_knp_via_env_or_subprocess(rt_spec, rt_in, "roundtrip")
        if knp_rt is not None:
            self.assertEqual(np.count_nonzero(pt_rt_np != knp_rt), 0)

    def test_checkpoint_equivalence_val(self) -> None:
        data_dir = REPO_ROOT / "data" / "train_test_20-03"
        pure_dir = REPO_ROOT / "runs" / "pure_altai"
        hyb_dir = REPO_ROOT / "runs" / "hybrid_altai"
        if not (data_dir / "train.parquet").exists() or not pure_dir.exists() or not hyb_dir.exists():
            self.skipTest("Legacy train_test_20-03 checkpoints/data not present")

        train = load_split(data_dir, "train")

        pure_meta = json.loads((pure_dir / "run.json").read_text(encoding="utf-8"))
        val_slice = slice(pure_meta["rows"]["val"][0], pure_meta["rows"]["val"][1])
        encoder = TelemetryEncoder.from_dict(json.loads((pure_dir / "encoder.json").read_text()))
        all_spikes_pure = encode_split(encoder, train)
        pure_spec = ah.load_altai_spec(pure_dir / "altai_spec.npz")
        pure_layers = altai_layers_from_spec(pure_spec)

        pt_pure_all, pt_pure_stats = forward_altai_layers(pure_layers, all_spikes_pure)
        np_pure_all, np_pure_stats = ah.simulate_altai_network(pure_spec, all_spikes_pure)
        pt_pure_val = pt_pure_all[val_slice.start : val_slice.stop - 1]
        np_pure_val = np_pure_all[val_slice.start : val_slice.stop - 1]
        self.assertEqual(int(np.count_nonzero(pt_pure_val != np_pure_val)), 0)
        self.assertEqual(pt_pure_stats["min_potential"], np_pure_stats["min_potential"])
        self.assertEqual(pt_pure_stats["max_potential"], np_pure_stats["max_potential"])

        knp_pure_all = _run_knp_via_env_or_subprocess(pure_spec, all_spikes_pure, "pure_val")
        if knp_pure_all is not None:
            knp_pure_val = knp_pure_all[val_slice.start : val_slice.stop - 1]
            self.assertEqual(int(np.count_nonzero(pt_pure_val != knp_pure_val)), 0)

        hyb_meta = json.loads((hyb_dir / "run.json").read_text(encoding="utf-8"))
        val_slice_h = slice(hyb_meta["rows"]["val"][0], hyb_meta["rows"]["val"][1])
        code_h = DeltaOutputCode.from_dict(json.loads((hyb_dir / "output_code.json").read_text()))
        model_h, ckpt_h = load_hybrid_bundle(hyb_dir, code_h)
        hyb_spec = ah.load_altai_spec(hyb_dir / "altai_spec.npz")
        hyb_layers = altai_layers_from_spec(hyb_spec)

        val_t = np.arange(val_slice_h.start, val_slice_h.stop - 1)
        x_val = torch.from_numpy(
            build_hybrid_inputs(train.values.astype(np.float32), ckpt_h["d_mad"], ckpt_h["v_fill"], val_t, window=model_h.window)
        )
        host_sp_val = model_h.encode_host_binary(x_val)

        pt_hyb_val, pt_hyb_stats = forward_altai_layers(hyb_layers, host_sp_val)
        np_hyb_val, np_hyb_stats = ah.simulate_altai_network(hyb_spec, host_sp_val)
        self.assertEqual(int(np.count_nonzero(pt_hyb_val != np_hyb_val)), 0)
        self.assertEqual(pt_hyb_stats["min_potential"], np_hyb_stats["min_potential"])
        self.assertEqual(pt_hyb_stats["max_potential"], np_hyb_stats["max_potential"])

        knp_hyb_val = _run_knp_via_env_or_subprocess(hyb_spec, host_sp_val, "hybrid_val")
        if knp_hyb_val is not None:
            self.assertEqual(int(np.count_nonzero(pt_hyb_val != knp_hyb_val)), 0)


if __name__ == "__main__":
    unittest.main()
