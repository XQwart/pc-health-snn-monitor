"""Модель Ветки B («Гибрид»: Host 1D-CNN + AltAI-2 AltAILIF SNN + обучаемый декодер).

Опора:
- Штатный паттерн KNP 2.0 ANN2SNN для регрессии с обучаемыми блоками
  кодирования и декодирования.
- Гибридный ANN-SNN пайплайн (Д. Ларионов, arXiv:2606.20151): компактный
  ANN-фронтенд на хосте извлекает устойчивые к сдвигу и пропускам признаки и
  кодирует их в разреженные бинарные спайки (<= 512 входов на ядро Алтай-2),
  а спайковая сердцевина AltAILIF (<= 4 уникальных веса на нейрон) формирует
  выходные спайки.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import altai_hardware as ah
from output_code import DeltaOutputCode


def build_hybrid_inputs(
    values: np.ndarray,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    indices: np.ndarray,
    window: int = 16,
    obs_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Строит каузальные инвариантные к сдвигу признаки (N, M, 4, W) для хост-CNN.

    Каналы на окне [t - W + 1 .. t]:
      0: (V_clean[s] - V_clean[s-1]) / d_mad  — нормированная минутная дельта
      1: (V_clean[s] - V_clean[t]) / d_mad    — локальная траектория относительно t
      2: (V_clean[s] - mean_W) / d_mad        — отклонение от скользящего среднего
      3: obs_mask[s] in {0, 1}                — индикатор наличия измерения
    Пропуски (obs_mask == 0 или нефинитные значения) заполняются строго каузально
    (forward-fill от последнего валидного наблюдения или v_fill из fit).
    """
    values = np.asarray(values, dtype=np.float32)
    t_len, n_metrics = values.shape
    if obs_mask is None:
        obs_mask_b = np.isfinite(values)
    else:
        obs_mask_b = np.asarray(obs_mask, dtype=np.bool_) & np.isfinite(values)

    v_clean = np.empty_like(values, dtype=np.float32)
    last_valid = np.asarray(v_fill, dtype=np.float32).copy()
    for t in range(t_len):
        m = obs_mask_b[t]
        row = last_valid.copy()
        row[m] = values[t, m]
        v_clean[t] = row
        last_valid = row

    indices = np.asarray(indices, dtype=np.int64)
    out = np.zeros((len(indices), n_metrics, 4, window), dtype=np.float32)
    d_mad_row = np.asarray(d_mad, dtype=np.float32)[None, :]

    for i, t in enumerate(indices):
        s0 = max(0, int(t) - window + 1)
        win = v_clean[s0 : int(t) + 1]
        mwin = obs_mask_b[s0 : int(t) + 1].astype(np.float32)
        if len(win) < window:
            pad_n = window - len(win)
            win = np.vstack([np.repeat(win[:1], pad_n, axis=0), win])
            mwin = np.vstack([np.zeros((pad_n, n_metrics), dtype=np.float32), mwin])
        prev = v_clean[max(0, int(t) - window) : max(0, int(t) - window) + 1] if s0 > 0 else win[:1]
        d_win = np.diff(np.vstack([prev, win]), axis=0) / d_mad_row
        rel_t = (win - win[-1:]) / d_mad_row
        rel_m = (win - win.mean(axis=0, keepdims=True)) / d_mad_row
        out[i, :, 0, :] = np.clip(d_win.T, -8.0, 8.0)
        out[i, :, 1, :] = np.clip(rel_t.T, -8.0, 8.0)
        out[i, :, 2, :] = np.clip(rel_m.T, -8.0, 8.0)
        out[i, :, 3, :] = mwin.T

    return out


class QuantClipSTE(torch.autograd.Function):
    """Straight-through квантование ReLU-активаций в B_bits уровней термометра [0, alpha]."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 1.2, levels: float = 3.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        c = torch.clamp(x / alpha, 0.0, 1.0)
        return (torch.round(c * levels) / levels) * alpha

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        inside = (x >= 0.0) & (x <= ctx.alpha)
        return grad_output * inside.float(), None, None


def quant_w4_ste(w: torch.Tensor) -> torch.Tensor:
    """Straight-through 4-уровневое квантование весов в прямом проходе."""
    with torch.no_grad():
        ab = w.abs()
        mx = ab.max(dim=-1, keepdim=True).values.clamp(min=1e-5)
        step = mx / 4.0
        wq = w.sign() * (torch.clamp(torch.round(ab / step), 0.0, 4.0) * step)
    return w + (wq - w).detach()


class HybridAltAINet(nn.Module):
    """Хост 1D-CNN энкодер признаков + SNN-классификатор порогов дельт."""

    def __init__(
        self,
        code: DeltaOutputCode,
        window: int = 16,
        emb_dim: int = 16,
        f_m: int = 24,
        b_bits: int = 3,
        alpha1: float = 1.2,
    ) -> None:
        super().__init__()
        n_m = len(code.metrics)
        self.n_metrics = n_m
        self.window = window
        self.emb_dim = emb_dim
        self.f_m = f_m
        self.b_bits = b_bits
        self.alpha1 = float(alpha1)

        # Компактный хост-экстрактор: общая по датчикам каузальная 1D-CNN + глобальный контекст
        self.conv1 = nn.Conv1d(4, 16, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=3, padding=0)
        self.m_emb = nn.Embedding(n_m, emb_dim)
        self.g_proj = nn.Linear(n_m * 4, 16)
        self.enc_m = nn.Linear(16 * 2 + 4 + emb_dim + 16, f_m)

        # SNN-сердцевина (общие веса при обучении, раскладывается в 84 блока AltAILIF на кристалле)
        self.snn_w = nn.Parameter(torch.empty(6, f_m))
        nn.init.kaiming_uniform_(self.snn_w, a=0.1)
        self.snn_b = nn.Parameter(torch.full((6,), -2.0))

        idxs: list[int] = []
        for j, ts in enumerate(code.thresholds):
            k_n = len(ts)
            for k in range(k_n):
                idxs.append(j * 6 + k)
            for k in range(k_n):
                idxs.append(j * 6 + 3 + k)
        self.register_buffer("out_idx", torch.tensor(idxs, dtype=torch.long))
        self.register_buffer("m_ids", torch.arange(n_m))
        self.drop = nn.Dropout(0.25)

    def encode_host_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Непрерывные признаки хоста (B, M, f_m) >= 0 до бинаризации термометром."""
        bsz, n_m, c_in, w_len = x.shape
        z = x.reshape(bsz * n_m, c_in, w_len)
        h1 = F.gelu(self.conv1(z))
        h2 = F.gelu(self.conv2(h1))
        f_loc = torch.cat([h1[:, :, -1], h2[:, :, -1], z[:, :, -1]], dim=-1).view(bsz, n_m, -1)
        g = torch.tanh(self.g_proj(x[:, :, :, -1].reshape(bsz, -1))).unsqueeze(1).expand(-1, n_m, -1)
        emb = self.m_emb(self.m_ids).unsqueeze(0).expand(bsz, -1, -1)
        return F.relu(self.enc_m(torch.cat([f_loc, emb, g], dim=-1)))

    def encode_host_binary(self, x: torch.Tensor) -> np.ndarray:
        """Детерминированное преобразование выхода хоста в бинарные спайки (N, M * f_m * b_bits)."""
        with torch.no_grad():
            a1 = self.encode_host_raw(x).cpu().numpy()
        ths = np.linspace(0.5 / self.b_bits, 1.0 - 0.5 / self.b_bits, self.b_bits)
        # (N, M, f_m, b_bits) -> (N, M * f_m * b_bits)
        bits = np.stack([(a1 >= th * self.alpha1).astype(np.uint8) for th in ths], axis=-1)
        return bits.reshape(len(a1), self.n_metrics * self.f_m * self.b_bits)

    def forward(self, x: torch.Tensor, quant: bool = True) -> torch.Tensor:
        a1 = self.encode_host_raw(x)
        if quant:
            s_in = QuantClipSTE.apply(a1, self.alpha1, float(self.b_bits))
        else:
            s_in = torch.clamp(a1, 0.0, self.alpha1)
        w = quant_w4_ste(self.snn_w) if quant else self.snn_w
        out_logits = F.linear(self.drop(s_in), w, self.snn_b)
        return out_logits.reshape(x.shape[0], self.n_metrics * 6)[:, self.out_idx]


def build_hybrid_altai_spec(
    model: HybridAltAINet,
    code: DeltaOutputCode,
    weight_cap: float = 36.0,
) -> ah.AltAINetworkSpec:
    """Экспортирует SNN-часть HybridAltAINet в блочно-разреженный AltAINetworkSpec."""
    n_m = model.n_metrics
    in_per_m = model.f_m * model.b_bits
    n_inputs_total = n_m * in_per_m
    n_outputs = code.n_outputs

    w_base = model.snn_w.detach().cpu().numpy().T * (model.alpha1 / float(model.b_bits))
    b_base = model.snn_b.detach().cpu().numpy()
    w_exp = np.repeat(w_base, model.b_bits, axis=0)  # (in_per_m, 6)
    wq_6, lq_6, tq_6, _ = ah.quantize_neuron_weights_4w(w_exp, b_base, weight_cap=weight_cap)

    pre_l: list[int] = []
    post_l: list[int] = []
    w_l: list[int] = []
    leak_out = np.zeros(n_outputs, dtype=np.int32)
    thr_out = np.ones(n_outputs, dtype=np.int32)

    # Маппинг локального индекса [0..5] в глобальный нейрон DeltaOutputCode
    out_cursor = 0
    for j, ts in enumerate(code.thresholds):
        k_n = len(ts)
        local_indices = list(range(k_n)) + list(range(3, 3 + k_n))
        in_base = j * in_per_m
        for loc_k in local_indices:
            leak_out[out_cursor] = int(lq_6[loc_k])
            thr_out[out_cursor] = int(tq_6[loc_k])
            col = wq_6[:, loc_k]
            nz = np.flatnonzero(col)
            for idx_in in nz:
                pre_l.append(int(in_base + idx_in))
                post_l.append(out_cursor)
                w_l.append(int(col[idx_in]))
            out_cursor += 1

    assert out_cursor == n_outputs

    out_pop = ah.AltAIPopulationSpec(
        name="output",
        n_neurons=n_outputs,
        activation_threshold=thr_out,
        potential_leak=leak_out,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=False,
        saturate=True,
        do_not_save=True,
    )
    proj = ah.AltAIProjectionSpec(
        name="host_spikes_to_output",
        src_pop="input",
        dst_pop="output",
        pre=np.array(pre_l, dtype=np.int32),
        post=np.array(post_l, dtype=np.int32),
        weight=np.array(w_l, dtype=np.int32),
        delay=1,
    )
    return ah.AltAINetworkSpec(
        n_inputs=n_inputs_total,
        populations=[out_pop],
        projections=[proj],
        output_pop="output",
        output_delay_ticks=1,
        ticks_per_sample=1,
    )


def decode_with_learned_weights(
    spikes: np.ndarray,
    code: DeltaOutputCode,
    dec_weights: np.ndarray,
) -> np.ndarray:
    """Обучаемый спайково-численный декодер по метрикам (при тишине даёт ровно 0.0)."""
    spikes = np.asarray(spikes, dtype=np.float64)
    out = np.zeros((spikes.shape[0], len(code.metrics)), dtype=np.float64)
    for j, ts in enumerate(code.thresholds):
        off = code._offsets[j]
        span = 2 * len(ts)
        out[:, j] = spikes[:, off : off + span] @ dec_weights[off : off + span]
    return out


def save_hybrid_bundle(
    run_dir: Path,
    model: HybridAltAINet,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    dec_weights: np.ndarray,
    code: DeltaOutputCode,
) -> None:
    """Сохраняет хост-экстрактор, параметры нормализации и обучаемый декодер."""
    cfg = {
        "n_metrics": model.n_metrics,
        "window": model.window,
        "emb_dim": model.emb_dim,
        "f_m": model.f_m,
        "b_bits": model.b_bits,
        "alpha1": model.alpha1,
    }
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "d_mad": np.asarray(d_mad, dtype=np.float32),
            "v_fill": np.asarray(v_fill, dtype=np.float32),
            "dec_weights": np.asarray(dec_weights, dtype=np.float64),
        },
        run_dir / "hybrid_host.pt",
    )
    np.savez_compressed(
        run_dir / "hybrid_host_meta.npz",
        d_mad=np.asarray(d_mad, dtype=np.float32),
        v_fill=np.asarray(v_fill, dtype=np.float32),
        dec_weights=np.asarray(dec_weights, dtype=np.float64),
    )
    (run_dir / "hybrid_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def load_hybrid_bundle(run_dir: Path, code: DeltaOutputCode) -> tuple[nn.Module, dict[str, Any]]:
    """Загружает хост-экстрактор (v1/v2, ANN-абляцию или seq-бейзлайн) и параметры декодера."""
    ckpt = torch.load(run_dir / "hybrid_host.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    arch = cfg.get("host_arch", "v1")
    if str(arch).startswith("seq_"):
        from seq_baselines import load_seq_model_from_ckpt

        return load_seq_model_from_ckpt(ckpt), ckpt
    if arch in ("ann_v1", "ann_v2"):
        model: nn.Module = HybridAnnNet(
            code=code,
            host_arch="v1" if arch == "ann_v1" else "v2",
            head_mode=cfg.get("head_mode", "mlp"),
            window=cfg["window"],
            emb_dim=cfg["emb_dim"],
            f_m=cfg["f_m"],
            b_bits=cfg["b_bits"],
            alpha1=cfg["alpha1"],
        )
    elif arch == "v2":
        model = HybridAltAINetV2(
            code=code,
            window=cfg["window"],
            emb_dim=cfg["emb_dim"],
            f_m=cfg["f_m"],
            b_bits=cfg["b_bits"],
            alpha1=cfg["alpha1"],
        )
    else:
        model = HybridAltAINet(
            code=code,
            window=cfg["window"],
            emb_dim=cfg["emb_dim"],
            f_m=cfg["f_m"],
            b_bits=cfg["b_bits"],
            alpha1=cfg["alpha1"],
        )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class HybridAltAINetV2(nn.Module):
    """Улучшенный хост 1D-CNN энкодер v2 (дилатационная каузальная CNN + сглаженный контекст)."""

    def __init__(
        self,
        code: DeltaOutputCode,
        window: int = 16,
        emb_dim: int = 16,
        f_m: int = 24,
        b_bits: int = 3,
        alpha1: float = 1.2,
    ) -> None:
        super().__init__()
        if window < 15:
            raise ValueError("HybridAltAINetV2 требует window >= 15 для каузальных дилатаций (1,2,4)")
        n_m = len(code.metrics)
        self.n_metrics = n_m
        self.window = int(window)
        self.emb_dim = int(emb_dim)
        self.f_m = int(f_m)
        self.b_bits = int(b_bits)
        self.alpha1 = float(alpha1)
        self.host_arch = "v2"

        self.conv1 = nn.Conv1d(4, 24, kernel_size=3, dilation=1, padding=0)
        self.conv2 = nn.Conv1d(24, 24, kernel_size=3, dilation=2, padding=0)
        self.conv3 = nn.Conv1d(24, 24, kernel_size=3, dilation=4, padding=0)
        self.m_emb = nn.Embedding(n_m, emb_dim)
        self.g_proj = nn.Linear(n_m * 4, 16)
        self.enc_m = nn.Linear(24 * 3 + 4 + 4 + emb_dim + 16, f_m)
        self.drop = nn.Dropout(0.15)
        self.register_buffer("m_ids", torch.arange(n_m))

    def encode_host_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Непрерывные признаки хоста (B, M, f_m) >= 0 до бинаризации 3-битным термометром."""
        bsz, n_m, c_in, w_len = x.shape
        z = x.reshape(bsz * n_m, c_in, w_len)
        h1 = F.gelu(self.conv1(z))
        h2 = F.gelu(self.conv2(h1))
        h3 = F.gelu(self.conv3(h2))
        z_last = z[:, :, -1]
        z_mean4 = z[:, :, -4:].mean(dim=-1)
        f_loc = torch.cat([h1[:, :, -1], h2[:, :, -1], h3[:, :, -1], z_last, z_mean4], dim=-1).view(bsz, n_m, -1)

        # Глобальный снимок усредняет последние 4 мин для устойчивости при пропусках на шаге t
        x_snap = torch.cat(
            [0.5 * x[:, :, :3, -1] + 0.5 * x[:, :, :3, -4:].mean(dim=-1), x[:, :, 3:4, -1]],
            dim=2,
        )
        g = torch.tanh(self.g_proj(x_snap.reshape(bsz, -1))).unsqueeze(1).expand(-1, n_m, -1)
        emb = self.m_emb(self.m_ids).unsqueeze(0).expand(bsz, -1, -1)
        feat = torch.cat([f_loc, emb, g], dim=-1)
        return F.relu(self.enc_m(self.drop(feat) if self.training else feat))

    def encode_host_spikes_soft(self, x: torch.Tensor) -> torch.Tensor:
        """Дифференцируемый термометр уровня для сквозного QAT с AltAILIFLayer.

        Возвращает [B, M * f_m * b_bits] в {0.0, 1.0} в forward с градиентом STE по порогу.
        """
        a1 = self.encode_host_raw(x)  # (B, M, f_m)
        ths = torch.linspace(0.5 / self.b_bits, 1.0 - 0.5 / self.b_bits, self.b_bits, device=a1.device, dtype=a1.dtype)
        ths = (ths * self.alpha1).view(1, 1, 1, self.b_bits)
        # Мягкий сдвиг для STE (аналог surrogate) через QuantClipSTE / clamp
        diff = a1.unsqueeze(-1) - ths
        hard = (diff >= 0.0).to(a1.dtype)
        # Straight-through на активном интервале [0, alpha1]
        soft = torch.clamp((a1.unsqueeze(-1) - ths) / (self.alpha1 / float(self.b_bits)) + 0.5, 0.0, 1.0)
        bits = soft + (hard - soft).detach()
        return bits.reshape(x.shape[0], self.n_metrics * self.f_m * self.b_bits)

    def encode_host_binary(self, x: torch.Tensor) -> np.ndarray:
        """Детерминированное преобразование выхода хоста в бинарные спайки uint8."""
        with torch.no_grad():
            a1 = self.encode_host_raw(x).cpu().numpy()
        ths = np.linspace(0.5 / self.b_bits, 1.0 - 0.5 / self.b_bits, self.b_bits)
        bits = np.stack([(a1 >= th * self.alpha1).astype(np.uint8) for th in ths], axis=-1)
        return bits.reshape(len(a1), self.n_metrics * self.f_m * self.b_bits)


def save_hybrid_v2_bundle(
    run_dir: Path,
    model: HybridAltAINetV2,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    dec_weights: np.ndarray,
    *,
    export_onnx: bool = True,
) -> Path | None:
    """Сохраняет HybridAltAINetV2 в совместимом формате hybrid_host.pt (+ опциональный ONNX)."""
    cfg = {
        "host_arch": "v2",
        "n_metrics": model.n_metrics,
        "window": model.window,
        "emb_dim": model.emb_dim,
        "f_m": model.f_m,
        "b_bits": model.b_bits,
        "alpha1": model.alpha1,
    }
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "d_mad": np.asarray(d_mad, dtype=np.float32),
            "v_fill": np.asarray(v_fill, dtype=np.float32),
            "dec_weights": np.asarray(dec_weights, dtype=np.float64),
        },
        run_dir / "hybrid_host.pt",
    )
    np.savez_compressed(
        run_dir / "hybrid_host_meta.npz",
        d_mad=np.asarray(d_mad, dtype=np.float32),
        v_fill=np.asarray(v_fill, dtype=np.float32),
        dec_weights=np.asarray(dec_weights, dtype=np.float64),
    )
    (run_dir / "hybrid_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if not export_onnx:
        return None
    try:
        model_cpu = copy.deepcopy(model).cpu().eval()

        class _HostOnnxWrapper(nn.Module):
            def __init__(self, m: HybridAltAINetV2):
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.m.encode_host_raw(x)

        dummy = torch.zeros(1, model.n_metrics, 4, model.window, dtype=torch.float32)
        onnx_path = run_dir / "hybrid_host.onnx"
        torch.onnx.export(
            _HostOnnxWrapper(model_cpu),
            dummy,
            onnx_path,
            input_names=["window_inputs"],
            output_names=["host_features"],
            dynamic_axes={"window_inputs": {0: "batch"}, "host_features": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        return onnx_path
    except Exception as exc:
        print(f"[warn] ONNX export failed: {exc}")
        return None


class PerMetricAnnHead(nn.Module):
    """Пометричная float32 MLP-голова (аналог по числу нейронов AltAILIF + декодер без квантования)."""

    def __init__(
        self,
        code: DeltaOutputCode,
        f_m: int = 24,
        max_hidden: int = 6,
        out_scale: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        n_m = len(code.metrics)
        self.n_metrics = n_m
        self.f_m = int(f_m)
        self.max_hidden = int(max_hidden)

        # Маска активных единиц [M, 6] повторяет структуру 384 нейронов DeltaOutputCode
        h_mask = torch.zeros(n_m, max_hidden, dtype=torch.float32)
        for j, ts in enumerate(code.thresholds):
            h_mask[j, : 2 * len(ts)] = 1.0
        self.register_buffer("h_mask", h_mask)

        scale_t = (
            torch.ones(n_m, dtype=torch.float32)
            if out_scale is None
            else torch.as_tensor(out_scale, dtype=torch.float32).clamp(min=1e-6)
        )
        self.register_buffer("out_scale", scale_t)

        self.w1 = nn.Parameter(torch.empty(n_m, max_hidden, self.f_m))
        self.b1 = nn.Parameter(torch.zeros(n_m, max_hidden))
        self.w2 = nn.Parameter(torch.empty(n_m, max_hidden))
        self.b2 = nn.Parameter(torch.zeros(n_m))
        nn.init.kaiming_uniform_(self.w1, a=0.1)
        nn.init.normal_(self.w2, mean=0.0, std=0.05)
        with torch.no_grad():
            self.w1.mul_(h_mask.unsqueeze(-1))
            self.w2.mul_(h_mask)

    def forward(self, a1: torch.Tensor) -> torch.Tensor:
        """a1: (B, M, f_m) -> (B, M) непрерывный прогноз дельт в float32."""
        h = F.gelu(torch.einsum("bmf,mhf->bmh", a1, self.w1) + self.b1) * self.h_mask
        return ((h * self.w2).sum(dim=-1) + self.b2) * self.out_scale


class HybridAnnNet(nn.Module):
    """Абляционная модель: идентичный 1D-CNN хост (v1 или v2) + непрерывная float32 ANN-голова."""

    def __init__(
        self,
        code: DeltaOutputCode,
        host_arch: str = "v2",
        head_mode: str = "mlp",
        window: int = 16,
        emb_dim: int = 16,
        f_m: int = 24,
        b_bits: int = 3,
        alpha1: float = 1.2,
        out_scale: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if host_arch not in ("v1", "v2"):
            raise ValueError(f"Неизвестный host_arch={host_arch!r}")
        if head_mode not in ("mlp", "bce"):
            raise ValueError(f"Неизвестный head_mode={head_mode!r}")
        if head_mode == "bce" and host_arch != "v1":
            raise ValueError("head_mode='bce' поддерживается только для host_arch='v1'")

        self.host_arch_base = host_arch
        self.host_arch = f"ann_{host_arch}"
        self.head_mode = head_mode
        self.n_metrics = len(code.metrics)
        self.window = int(window)
        self.emb_dim = int(emb_dim)
        self.f_m = int(f_m)
        self.b_bits = int(b_bits)
        self.alpha1 = float(alpha1)

        if host_arch == "v1":
            self.host: nn.Module = HybridAltAINet(
                code=code, window=window, emb_dim=emb_dim, f_m=f_m, b_bits=b_bits, alpha1=alpha1
            )
            if head_mode == "mlp":
                self.host.snn_w.requires_grad_(False)
                self.host.snn_b.requires_grad_(False)
        else:
            self.host = HybridAltAINetV2(
                code=code, window=window, emb_dim=emb_dim, f_m=f_m, b_bits=b_bits, alpha1=alpha1
            )

        self.ann_head = (
            PerMetricAnnHead(code=code, f_m=f_m, out_scale=out_scale) if head_mode == "mlp" else None
        )

    def active_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.host.encode_host_raw(x)
        if self.head_mode == "bce":
            assert isinstance(self.host, HybridAltAINet)
            out_logits = F.linear(self.host.drop(a1), self.host.snn_w, self.host.snn_b)
            return out_logits.reshape(x.shape[0], self.n_metrics * 6)[:, self.host.out_idx]
        assert self.ann_head is not None
        if self.host_arch_base == "v1":
            assert isinstance(self.host, HybridAltAINet)
            a1 = self.host.drop(a1)
        return self.ann_head(a1)

    @torch.no_grad()
    def predict_deltas(
        self,
        x: torch.Tensor,
        code: DeltaOutputCode | None = None,
        dec_weights: np.ndarray | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Вычисляет float32-прогноз дельт по батчам."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        preds: list[np.ndarray] = []
        for i0 in range(0, x.shape[0], batch_size):
            xb = x[i0 : i0 + batch_size].to(dev)
            out = self.forward(xb)
            if self.head_mode == "bce":
                assert code is not None and dec_weights is not None
                active = (out >= 0.0).cpu().numpy().astype(np.float64)
                preds.append(decode_with_learned_weights(active, code, dec_weights))
            else:
                preds.append(out.cpu().numpy().astype(np.float64))
        if was_training:
            self.train()
        return np.vstack(preds) if preds else np.zeros((0, self.n_metrics), dtype=np.float64)


def save_ann_bundle(
    run_dir: Path,
    model: HybridAnnNet,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    dec_weights: np.ndarray | None = None,
) -> None:
    """Сохраняет абляционную модель Host 1D-CNN + float32 ANN в hybrid_host.pt."""
    cfg = {
        "host_arch": model.host_arch,
        "head_mode": model.head_mode,
        "n_metrics": model.n_metrics,
        "window": model.window,
        "emb_dim": model.emb_dim,
        "f_m": model.f_m,
        "b_bits": model.b_bits,
        "alpha1": model.alpha1,
    }
    dw = np.zeros(0, dtype=np.float64) if dec_weights is None else np.asarray(dec_weights, dtype=np.float64)
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "d_mad": np.asarray(d_mad, dtype=np.float32),
            "v_fill": np.asarray(v_fill, dtype=np.float32),
            "dec_weights": dw,
        },
        run_dir / "hybrid_host.pt",
    )
    (run_dir / "hybrid_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
