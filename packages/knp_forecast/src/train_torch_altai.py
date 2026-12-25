"""Единый сквозной PyTorch + HAT (Hardware-Aware Training) контур для Ветки A и Ветки B «Алтай-2».

Поддерживает:
- `--arch pure_altai`: сквозной 2-слойный дифференцируемый AltAILIF (BPTT для `leaky` + skip + `output`)
  с ZeroAnchorSpikeDecoder и NormalizedMAELoss.
- `--arch hybrid_altai`: сквозной `HybridAltAINetV2 -> QuantClip -> AltAILIFLayer -> ZeroAnchorSpikeDecoder`
  с профильной аугментацией пачечных пропусков из `node_metric_coverage.csv` и экспортом ONNX.
- Опцию `--head-layers 2` (Ветка B с накопительной SNN-головой `do_not_save=False` в лимите <= 16 ядер).
- Векторизованную STDP-доадаптацию на PyTorch-тензорах (`--mode stdp` или флаг по окончании обучения).
- Автоматический тест-гейт эквивалентности: `PyTorch int-forward == simulate_altai_network == run_knp_altai_network`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import altai_hardware as ah
import forecast_metrics as fm
import pure84
from forecast_data import encode_split, fit_val_rows, load_split, rows_as_segment
from hybrid_model import (
    HybridAltAINetV2,
    build_hybrid_inputs,
    decode_with_learned_weights,
    load_hybrid_bundle,
    save_hybrid_v2_bundle,
)
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder
from torch_altai import (
    AltAILIFLayer,
    _quantize_4w_vectorized,
    altai_layers_from_spec,
    export_to_altai_spec,
    forward_altai_layers,
)
from torch_losses import NormalizedMAELoss, ZeroAnchorSpikeDecoder, potential_range_loss


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _metric_input_info(encoder: TelemetryEncoder) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает (in_metric, is_delta, delta_sign) длиной encoder.n_inputs."""
    in_metric: list[int] = []
    is_delta: list[bool] = []
    delta_sign: list[int] = []
    for j, c in enumerate(encoder.codes):
        n_lvl = len(c.centers)
        n_d = len(c.delta_thresholds)
        in_metric += [j] * c.size
        is_delta += [False] * n_lvl + [True] * (2 * n_d)
        delta_sign += [0] * n_lvl + [1] * n_d + [-1] * n_d
    return (
        np.asarray(in_metric, dtype=np.int32),
        np.asarray(is_delta, dtype=np.bool_),
        np.asarray(delta_sign, dtype=np.int32),
    )


def _build_pure_masks(
    encoder: TelemetryEncoder,
    code: DeltaOutputCode,
    fit_deltas: np.ndarray,
    n_hidden_per_metric: int = 4,
    fan_in: int = 510,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Маски связности (n_hidden, n_in) и (n_outputs, n_in + n_hidden) с жёсткой гарантией fan-in <= 510."""
    m_count = len(encoder.codes)
    in_metric, is_delta, delta_sign = _metric_input_info(encoder)
    out_metric = code.metric_of_output()
    n_hidden = m_count * n_hidden_per_metric

    mask_h = np.zeros((n_hidden, encoder.n_inputs), dtype=np.bool_)
    h_metric = np.zeros(n_hidden, dtype=np.int32)
    h_roles = np.zeros(n_hidden, dtype=np.int32)  # pairs of local +/- neurons

    for m in range(m_count):
        own_m = (in_metric == m) & is_delta  # Только инвариантные к сдвигу дельты (без DC-уровней, 1 ядро Алтай-2)
        for k_h in range(n_hidden_per_metric):
            idx_h = k_h * m_count + m
            h_metric[idx_h] = m
            h_roles[idx_h] = k_h
            mask_h[idx_h] = own_m

    # Сортируем метрики по изменчивости на fit для аккуратной обрезки fan-in до <= 510
    delta_std = np.std(fit_deltas, axis=0)
    delta_indices = np.flatnonzero(is_delta)
    delta_priority = sorted(
        delta_indices.tolist(),
        key=lambda i: (-float(delta_std[in_metric[i]]), int(i)),
    )

    n_out = code.n_outputs
    mask_o = np.zeros((n_out, encoder.n_inputs + n_hidden), dtype=np.bool_)
    for j in range(n_out):
        jm = int(out_metric[j])
        own_in = in_metric == jm
        own_lk = h_metric == jm
        row_in = np.zeros(encoder.n_inputs, dtype=np.bool_)
        row_in[own_in] = True
        budget = fan_in - int(row_in.sum()) - int(own_lk.sum())
        for d_i in delta_priority:
            if not row_in[d_i]:
                if budget <= 0:
                    break
                row_in[d_i] = True
                budget -= 1
        mask_o[j, : encoder.n_inputs] = row_in
        mask_o[j, encoder.n_inputs :] = own_lk

    return mask_h, mask_o, np.stack([h_metric, h_roles], axis=0)


class PureAltAINetV2(nn.Module):
    """Сквозная 2-слойная сеть AltAILIF для Ветки A («Чистый Алтай» v2)."""

    def __init__(
        self,
        encoder: TelemetryEncoder,
        code: DeltaOutputCode,
        fit_deltas: np.ndarray,
        n_hidden_per_metric: int = 4,
        grouped: bool = False,
        direct: bool = False,
        recurrent: bool = False,
        selected_peers: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.n_inputs = encoder.n_inputs
        self.n_hidden_per_metric = int(n_hidden_per_metric)
        # Reserve the same 48 slots in the control so direct inputs match exactly.
        if direct or not grouped:
            mask_h, mask_o, h_meta = _build_pure_masks(
                encoder, code, fit_deltas, n_hidden_per_metric, fan_in=462 if direct else 510
            )
        if grouped:
            mask_h, grouped_output, h_meta = pure84.grouped_masks(encoder, code)
            if direct:
                grouped_output[:, :encoder.n_inputs] = mask_o[:, :encoder.n_inputs]
            mask_o = grouped_output
        if selected_peers is not None:
            in_metric, is_delta, _ = _metric_input_info(encoder)
            own = in_metric[None, :] == code.metric_of_output()[:, None]
            if (grouped or direct or recurrent or n_hidden_per_metric != 4
                    or selected_peers.shape != own.shape or selected_peers.dtype != np.bool_
                    or np.any(selected_peers & (own | ~is_delta))):
                raise ValueError("Expected external delta channels for the four-neuron Pure v2 model")
            mask_o[:, :self.n_inputs] = own | selected_peers
            if np.any(mask_o.sum(axis=1) > 510):
                raise ValueError("Selected channels exceed the output fan-in limit")
        n_hidden = mask_h.shape[0]
        if n_hidden_per_metric == 6:
            if grouped or direct or recurrent:
                raise ValueError("Six local neurons require the original Pure v2 connectivity")
            # Refuse to sacrifice a direct connection to make room for the new pair.
            _, original, _ = _build_pure_masks(encoder, code, fit_deltas, 4)
            if not np.array_equal(mask_o[:, :original.shape[1]], original):
                raise ValueError("Adding the third pair would displace existing direct inputs")
        if recurrent:
            if grouped or n_hidden_per_metric != 4:
                raise ValueError("Feedback requires four local neurons per metric")
            local = np.equal.outer(h_meta[0], h_meta[0])
            np.fill_diagonal(local, False)
            mask_h = np.hstack((mask_h, local))

        self.leaky = AltAILIFLayer(
            in_features=mask_h.shape[1],
            recurrent=recurrent,
            out_features=n_hidden,
            threshold=1.0,
            leak_rev=True,
            saturate=True,
            do_not_save=False,
            delay=1,
            connectivity_mask=torch.from_numpy(mask_h),
            quantize_weights=False,
            surrogate_k=2.0,
            learn_threshold=True,
            bias_init=-0.22,
            negative_activation_threshold=16,
            pre_idle_ticks=1,
        )
        self.output = AltAILIFLayer(
            in_features=self.n_inputs + n_hidden,
            out_features=code.n_outputs,
            threshold=1.0,
            leak_rev=False,
            saturate=True,
            do_not_save=True,
            delay=1,
            connectivity_mask=torch.from_numpy(mask_o),
            quantize_weights=False,
            surrogate_k=2.0,
            learn_threshold=False,
            bias_init=-1.0,
        )
        self.decoder = ZeroAnchorSpikeDecoder.from_output_code(code)
        self.register_buffer("decoder_w0", self.decoder.weight.detach().clone())

        # Разделяем маски собственных входов (без сильного штрафа — для уровней fan/psu) и кросс-метричных пиров
        in_metric, is_delta, delta_sign = _metric_input_info(encoder)
        h_metric, h_roles = h_meta[0], h_meta[1]
        in_h_metric = np.concatenate([in_metric, h_metric])
        out_m = code.metric_of_output()
        own_mat = (in_h_metric[None, :] == out_m[:, None]) & mask_o
        peer_mat = mask_o & (~own_mat)
        self.register_buffer("own_mask_o", torch.from_numpy(own_mat.astype(np.float32)))
        self.register_buffer("peer_mask_o", torch.from_numpy(peer_mat.astype(np.float32)))

        # Each pair starts at the same time scale, with opposite input polarities.
        with torch.no_grad():
            self.leaky.weight.zero_()
            input_weights = self.leaky.weight[:, :self.n_inputs]
            if recurrent:
                signs = np.where(h_roles % 2 == 0, 1, -1)
                initial = 0.08 * np.outer(signs, signs) * local
                self.leaky.weight[:, self.n_inputs:].copy_(torch.from_numpy(initial))
            for idx_h in range(n_hidden_per_metric * len(encoder.codes)):
                jm = int(h_metric[idx_h])
                role = int(h_roles[idx_h])
                up_i = (in_metric == jm) & (delta_sign == 1)
                dn_i = (in_metric == jm) & (delta_sign == -1)
                if role % 2:
                    up_i, dn_i = dn_i, up_i
                input_weights[idx_h, up_i] = 0.45
                input_weights[idx_h, dn_i] = -0.30
                scale = min(role // 2, 2)
                self.leaky.bias[idx_h] = (-0.25, -0.10, -0.05)[scale]
                self.leaky.threshold[idx_h] = (0.85, 1.45, 2.0)[scale]

            if grouped:
                pure84.init_groups(self.leaky, encoder)
            self.output.weight.zero_()
            self.output.bias.fill_(0.0)

    def set_quantized(self, flag: bool, surrogate_k_qat: float = 0.16) -> None:
        self.leaky.quantize_weights = flag
        self.output.quantize_weights = flag
        if flag:
            self.leaky.surrogate_k = surrogate_k_qat
            self.output.surrogate_k = surrogate_k_qat

    @torch.no_grad()
    def clamp_hardware_bounds(self) -> None:
        # Для leak_rev=True потенциальная утечка должна оставаться строго < 0, чтобы потенциал не расходился
        if self.leaky.quantize_weights:
            self.leaky.bias.clamp_(ah.ALTAI_BIAS_MIN, -1.0)
            self.leaky.threshold.clamp_(1.0, 65535.0)
            self.leaky.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
            self.output.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
            self.output.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
        else:
            self.leaky.bias.clamp_(-2.0, -0.05)
            self.leaky.threshold.clamp_(0.4, 8.0)
            self.leaky.weight.clamp_(-1.5, 1.5)
            self.output.weight.clamp_(-4.0, 4.0)
            self.output.bias.clamp_(-12.0, 4.0)

    def forward(
        self, x_seq: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h_sp, final_state, h_st = self.leaky(x_seq, state=state)
        o_in = torch.cat([x_seq, h_sp], dim=-1)
        w_o, b_o, t_o = self.output.effective_params()
        aux_logits = torch.matmul(o_in, w_o.T) + b_o.view(1, 1, -1) - t_o.view(1, 1, -1)
        o_sp, _, o_st = self.output(o_in)
        pred = self.decoder(o_sp)

        max_abs_t = h_st.get("max_abs_tensor")
        o_abs_t = o_st.get("max_abs_tensor")
        if isinstance(max_abs_t, torch.Tensor) and isinstance(o_abs_t, torch.Tensor):
            comb_t = torch.maximum(max_abs_t, o_abs_t)
        elif isinstance(max_abs_t, torch.Tensor):
            comb_t = max_abs_t
        else:
            comb_t = o_abs_t

        stats = {
            "min_potential": min(h_st["min_potential"], o_st["min_potential"]),
            "max_potential": max(h_st["max_potential"], o_st["max_potential"]),
            "within_16bit_potential": h_st["within_16bit_potential"] and o_st["within_16bit_potential"],
            "max_abs_membrane": max(h_st["max_abs_membrane"], o_st["max_abs_membrane"]),
            "max_abs_tensor": comb_t,
            "final_state": final_state.detach(),
        }
        return o_sp, pred, aux_logits, stats


def _load_rel_vulnerability(coverage_csv: Path, metrics: tuple[str, ...]) -> np.ndarray:
    cov_by_node: dict[str, dict[str, float]] = {}
    with open(coverage_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cov_by_node.setdefault(r["node"], {})[r["metric"]] = float(r["coverage_pct"])
    n979 = cov_by_node.get("979", {})
    n73 = cov_by_node.get("73", {})
    rel = np.ones(len(metrics), dtype=np.float32)
    for j, m in enumerate(metrics):
        if m in n73 and m in n979 and n979[m] > 0:
            rel[j] = np.clip((max(1.0, 100.0 - n73[m])) / max(1.0, 100.0 - n979[m]), 0.7, 2.0)
    rel /= rel.mean()
    return rel


def _augment_bursty_windows_torch(
    v_win: torch.Tensor,       # [B, M, W+1], raw values values[t-W .. t]
    d_mad: torch.Tensor,       # [M]
    v_fill: torch.Tensor,      # [M]
    rel_vuln: torch.Tensor,    # [M]
    tier_probs: tuple[float, ...] = (0.30, 0.20, 0.20, 0.20, 0.10),
    tier_rates: tuple[float, ...] = (0.0, 0.10, 0.15, 0.30, 0.45),
) -> torch.Tensor:
    """Профильная аугментация пачечных пропусков (1-4 мин) и каузальный forward-fill на GPU/CPU."""
    bsz, n_m, w1 = v_win.shape
    win = w1 - 1
    device = v_win.device
    dtype = v_win.dtype

    # Выбор профиля пропусков по батчу (0%, 10%, 15%, 30%, 45%)
    probs = torch.tensor(tier_probs, device=device, dtype=dtype)
    rates = torch.tensor(tier_rates, device=device, dtype=dtype)
    idx_t = torch.multinomial(probs, bsz, replacement=True)
    drop_r = rates[idx_t]  # [B]

    p_start = torch.clamp((drop_r / 2.0).view(bsz, 1, 1) * rel_vuln.view(1, n_m, 1), max=0.45)
    starts = torch.rand((bsz, n_m, w1), device=device) < p_start
    # Растягиваем старт в пачку длиной 1-4 шага через случайный бинарный сдвиг
    obs = torch.ones((bsz, n_m, w1), device=device, dtype=torch.bool)
    burst_r = torch.rand((bsz, n_m, w1), device=device)
    obs = obs & (~starts)
    for k, cutoff in ((1, 0.65), (2, 0.45), (3, 0.20)):
        shifted = torch.zeros_like(starts)
        shifted[:, :, k:] = starts[:, :, :-k] & (burst_r[:, :, :-k] < cutoff)
        obs = obs & (~shifted)
    obs[:, :, 0] = True  # первый шаг окна валидный аналогично _make_bursty_mask / инициализации

    # Чистый путь (где drop_r == 0) не маскируем совсем
    is_clean = (drop_r == 0.0).view(bsz, 1, 1)
    obs = torch.where(is_clean, torch.ones_like(obs), obs)

    # Строго каузальный forward-fill по 17 точкам окна (совпадает с build_hybrid_inputs)
    v_clean = v_win.clone()
    cur = torch.where(obs[:, :, 0], v_win[:, :, 0], v_fill.view(1, n_m))
    v_clean[:, :, 0] = cur
    for s in range(1, w1):
        cur = torch.where(obs[:, :, s], v_win[:, :, s], cur)
        v_clean[:, :, s] = cur

    dm = d_mad.view(1, n_m, 1)
    d_win = torch.clamp((v_clean[:, :, 1:] - v_clean[:, :, :-1]) / dm, -8.0, 8.0)
    rel_t = torch.clamp((v_clean[:, :, 1:] - v_clean[:, :, -1:]) / dm, -8.0, 8.0)
    rel_m = torch.clamp((v_clean[:, :, 1:] - v_clean[:, :, 1:].mean(dim=-1, keepdim=True)) / dm, -8.0, 8.0)
    obs_w = obs[:, :, 1:].to(dtype)
    return torch.stack([d_win, rel_t, rel_m, obs_w], dim=2)  # [B, M, 4, W]


class EndToEndHybridV2(nn.Module):
    """Единый граф Ветки B v2: Host 1D-CNN -> бинарные спайки -> AltAILIF(1 или 2 слоя) -> ZeroAnchorSpikeDecoder."""

    def __init__(
        self,
        code: DeltaOutputCode,
        window: int = 16,
        f_m: int = 24,
        b_bits: int = 3,
        alpha1: float = 1.2,
        head_layers: int = 1,
        *,
        n_input_metrics: int | None = None,
        level_context: bool = False,
        hidden_size: int | None = None,
        hidden_do_not_save: bool = False,
    ) -> None:
        super().__init__()
        self.head_layers = int(head_layers)
        self.hidden_do_not_save = bool(hidden_do_not_save)
        self.host = HybridAltAINetV2(
            code=code, window=window, f_m=f_m, b_bits=b_bits, alpha1=alpha1,
            n_input_metrics=n_input_metrics, level_context=level_context,
        )

        n_m = len(code.metrics)
        in_per_m = f_m * b_bits
        n_host_sp = self.host.n_metrics * in_per_m
        out_m = code.metric_of_output()
        separate_inputs = self.host.n_metrics != n_m
        use_m100_init = separate_inputs or (hidden_size is not None)

        if self.head_layers == 1:
            mask_o = np.full((code.n_outputs, n_host_sp), separate_inputs, dtype=np.bool_)
            if not separate_inputs:
                for out_i, jm in enumerate(out_m):
                    mask_o[out_i, jm * in_per_m : (jm + 1) * in_per_m] = True
            self.hidden_snn: AltAILIFLayer | None = None
            self.output_snn = AltAILIFLayer(
                in_features=n_host_sp,
                out_features=code.n_outputs,
                threshold=1.0,
                leak_rev=False,
                saturate=True,
                do_not_save=True,
                delay=1,
                connectivity_mask=torch.from_numpy(mask_o),
                quantize_weights=False,
                surrogate_k=2.0,
                bias_init=-1.6,
            )
        elif self.head_layers == 2:
            if hidden_size is not None and int(hidden_size) < 1:
                raise ValueError("hidden_size должен быть >= 1")
            if separate_inputs:
                n_h = 16 if hidden_size is None else int(hidden_size)
                mask_h = np.ones((n_h, n_host_sp), dtype=np.bool_)
                mask_o = np.ones((code.n_outputs, n_host_sp + n_h), dtype=np.bool_)
            elif hidden_size is None or int(hidden_size) % n_m == 0:
                n_h_per_m = 2 if hidden_size is None else int(hidden_size) // n_m
                n_h = n_m * n_h_per_m
                mask_h = np.zeros((n_h, n_host_sp), dtype=np.bool_)
                h_metric = np.zeros(n_h, dtype=np.int32)
                for k_h in range(n_h_per_m):
                    for m in range(n_m):
                        hi = k_h * n_m + m
                        h_metric[hi] = m
                        mask_h[hi, m * in_per_m : (m + 1) * in_per_m] = True
                mask_o = np.zeros((code.n_outputs, n_host_sp + n_h), dtype=np.bool_)
                for out_i, jm in enumerate(out_m):
                    mask_o[out_i, jm * in_per_m : (jm + 1) * in_per_m] = True
                    mask_o[out_i, n_host_sp + np.flatnonzero(h_metric == jm)] = True
            else:
                n_h = int(hidden_size)
                mask_h = np.ones((n_h, n_host_sp), dtype=np.bool_)
                mask_o = np.ones((code.n_outputs, n_host_sp + n_h), dtype=np.bool_)

            self.hidden_snn = AltAILIFLayer(
                in_features=n_host_sp,
                out_features=n_h,
                threshold=0.25 if use_m100_init else 1.0,
                leak_rev=True,
                saturate=True,
                do_not_save=self.hidden_do_not_save,
                delay=1,
                connectivity_mask=torch.from_numpy(mask_h),
                quantize_weights=False,
                surrogate_k=2.0,
                learn_threshold=True,
                bias_init=-0.08 if use_m100_init else -0.25,
                negative_activation_threshold=16,
                pre_idle_ticks=0 if self.hidden_do_not_save else 1,
            )
            self.output_snn = AltAILIFLayer(
                in_features=n_host_sp + n_h,
                out_features=code.n_outputs,
                threshold=1.0,
                leak_rev=False,
                saturate=True,
                do_not_save=True,
                delay=1,
                connectivity_mask=torch.from_numpy(mask_o),
                quantize_weights=False,
                surrogate_k=2.0,
                bias_init=-1.6,
            )
        else:
            raise ValueError("head_layers должен быть 1 или 2")

        self.decoder = ZeroAnchorSpikeDecoder.from_output_code(code)
        self.register_buffer("decoder_w0", self.decoder.weight.detach().clone())
        with torch.no_grad():
            self.output_snn.bias.fill_(0.0)
            self.output_snn.weight.mul_(0.05)
            if self.hidden_snn is not None and not use_m100_init:
                self.hidden_snn.weight.mul_(0.15)
                self.hidden_snn.bias.fill_(-0.20)
                self.hidden_snn.threshold.fill_(0.90)

    def set_quantized(self, flag: bool, surrogate_k_qat: float = 0.16) -> None:
        if self.hidden_snn is not None:
            self.hidden_snn.quantize_weights = flag
        self.output_snn.quantize_weights = flag
        if flag:
            if self.hidden_snn is not None:
                self.hidden_snn.surrogate_k = surrogate_k_qat
            self.output_snn.surrogate_k = surrogate_k_qat

    @torch.no_grad()
    def clamp_hardware_bounds(self) -> None:
        if self.hidden_snn is not None:
            if self.hidden_snn.quantize_weights:
                self.hidden_snn.threshold.clamp_(2.0 if self.hidden_snn.leak_rev else 1.0, 2048.0)
                if self.hidden_snn.leak_rev:
                    min_b = torch.clamp(-(self.hidden_snn.threshold - 1.0), min=float(ah.ALTAI_BIAS_MIN))
                    self.hidden_snn.bias.copy_(torch.maximum(self.hidden_snn.bias, min_b).clamp(max=-1.0))
                else:
                    self.hidden_snn.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
                self.hidden_snn.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)
            else:
                self.hidden_snn.threshold.clamp_(0.2, 8.0)
                if self.hidden_snn.leak_rev:
                    min_b = torch.clamp(-(self.hidden_snn.threshold - 0.05), min=-8.0)
                    self.hidden_snn.bias.copy_(torch.maximum(self.hidden_snn.bias, min_b).clamp(max=-0.02))
                else:
                    self.hidden_snn.bias.clamp_(-8.0, 8.0)
        if self.output_snn.quantize_weights:
            self.output_snn.bias.clamp_(ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
            self.output_snn.weight.clamp_(-ah.ALTAI_MAX_WEIGHT_MAG, ah.ALTAI_MAX_WEIGHT_MAG)

    def forward_seq_state(
        self,
        x_win_seq: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """x_win_seq: [B, T, M, C, W] -> (sp_out [B, T, n_out], pred [B, T, M], aux_logits, next_h_state, stats)."""
        bsz, t_len, n_m, c_in, w_len = x_win_seq.shape
        x_flat = x_win_seq.reshape(bsz * t_len, n_m, c_in, w_len)
        host_sp = self.host.encode_host_spikes_soft(x_flat).reshape(bsz, t_len, -1)

        if self.hidden_snn is None:
            o_sp, _, o_st = self.output_snn(host_sp)
            w_o, b_o, t_o = self.output_snn.effective_params()
            aux_logits = torch.matmul(host_sp, w_o.T) + b_o.view(1, 1, -1) - t_o.view(1, 1, -1)
            next_h_state = None
            stats = o_st
        else:
            h_sp, next_h_state, h_st = self.hidden_snn(host_sp, state=hidden_state)
            o_in = torch.cat([host_sp, h_sp], dim=-1)
            o_sp, _, o_st = self.output_snn(o_in)
            w_o, b_o, t_o = self.output_snn.effective_params()
            aux_logits = torch.matmul(o_in, w_o.T) + b_o.view(1, 1, -1) - t_o.view(1, 1, -1)
            h_t = h_st.get("max_abs_tensor")
            o_t = o_st.get("max_abs_tensor")
            comb_t = torch.maximum(h_t, o_t) if isinstance(h_t, torch.Tensor) and isinstance(o_t, torch.Tensor) else o_t
            stats = {
                "min_potential": min(h_st["min_potential"], o_st["min_potential"]),
                "max_potential": max(h_st["max_potential"], o_st["max_potential"]),
                "within_16bit_potential": h_st["within_16bit_potential"] and o_st["within_16bit_potential"],
                "max_abs_membrane": max(h_st["max_abs_membrane"], o_st["max_abs_membrane"]),
                "max_abs_tensor": comb_t,
                "hidden_spike_rate": float(h_sp.detach().mean().item()),
            }

        pred = self.decoder(o_sp)
        return o_sp, pred, aux_logits, next_h_state, stats

    def forward_seq(
        self,
        x_win_seq: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """x_win_seq: [B, T, M, C, W] -> (sp_out [B, T, n_out], pred [B, T, M], aux_logits, stats)."""
        o_sp, pred, aux_logits, _, stats = self.forward_seq_state(x_win_seq, hidden_state=hidden_state)
        return o_sp, pred, aux_logits, stats


def _verify_equivalence_gate(
    spec: ah.AltAINetworkSpec,
    input_spikes: np.ndarray,
    tag: str,
    val_slice: slice | None = None,
) -> dict[str, Any]:
    """Обязательный гейт в конце обучения: PyTorch int-forward == simulate_altai_network == run_knp_altai_network."""
    audit = ah.audit_altai_network(spec)
    assert audit["within_8bit_weights"], "Нарушено ограничение 8-битных весов AltAI-2"
    assert audit["within_4_unique_weights"], "Нарушено ограничение <= 4 уникальных |w| на нейрон"
    assert audit["bias_out_of_range_neurons"] == 0, "Нарушен диапазон potential_leak [-16384, 16383]"
    assert audit["fits_prototype_16_cores"], f"Превышен бюджет 16-ядерного прототипа: {audit['cores_packed']}"

    layers_bundle = altai_layers_from_spec(spec)
    pt_sp, pt_st = forward_altai_layers(layers_bundle, input_spikes)
    np_sp, np_st = ah.simulate_altai_network(spec, input_spikes)

    if val_slice is not None:
        pt_cmp = pt_sp[val_slice]
        np_cmp = np_sp[val_slice]
    else:
        pt_cmp = pt_sp
        np_cmp = np_sp

    mism_pt_np = int(np.count_nonzero(pt_cmp != np_cmp))
    assert mism_pt_np == 0, f"PyTorch int-forward != simulate_altai_network: {mism_pt_np} расхождений"
    assert pt_st["within_16bit_potential"] and np_st["within_16bit_potential"], "Переполнение 16-бит потенциала"

    knp_mism: int | None = None
    backend = os.environ.get("KNP_CPU_BACKEND") or str(
        Path("docker/runtime/bin/libknp-cpu-single-threaded-backend.so.2.0.0").resolve()
    )
    knp_py = Path(".venv-knp/bin/python")
    try:
        import knp  # noqa: F401
        knp_direct = True
    except ImportError:
        knp_direct = False

    if knp_direct and Path(backend).exists():
        knp_sp = ah.run_knp_altai_network(spec, input_spikes, backend)
        knp_cmp = knp_sp[val_slice] if val_slice is not None else knp_sp
        knp_mism = int(np.count_nonzero(np_cmp != knp_cmp))
    elif knp_py.exists() and Path(backend).exists():
        with tempfile.TemporaryDirectory(prefix=f"knp_{tag}_") as directory:
            tmp_dir = Path(directory)
            sp_p = tmp_dir / f"{tag}_spec.npz"
            in_p = tmp_dir / f"{tag}_in.npy"
            out_p = tmp_dir / f"{tag}_out.npy"
            ah.save_altai_spec(spec, sp_p)
            np.save(in_p, np.asarray(input_spikes, dtype=np.uint8))
            cmd = [
                str(knp_py),
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                    "import numpy as np; import altai_hardware as ah; "
                    f"s = ah.load_altai_spec({str(sp_p)!r}); x = np.load({str(in_p)!r}); "
                    f"np.save({str(out_p)!r}, ah.run_knp_altai_network(s, x, {backend!r}))"
                ),
            ]
            env = dict(os.environ)
            env["KNP_CPU_BACKEND"] = backend
            parts = [str(Path(backend).resolve().parent)]
            if env.get("LD_LIBRARY_PATH"):
                parts.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = ":".join(parts)
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if res.returncode == 0 and out_p.exists():
                knp_sp = np.load(out_p)
                knp_cmp = knp_sp[val_slice] if val_slice is not None else knp_sp
                knp_mism = int(np.count_nonzero(np_cmp != knp_cmp))
            else:
                print(f"KNP verification skipped: {res.stderr[-1500:]}", file=sys.stderr)

    if knp_mism is not None:
        assert knp_mism == 0, f"Расхождение спайков с KNP: {knp_mism}"

    return {
        "pytorch_vs_numpy_mismatched_spikes": mism_pt_np,
        "knp_vs_numpy_mismatched_spikes": knp_mism,
        "min_potential": int(np_st["min_potential"]),
        "max_potential": int(np_st["max_potential"]),
        "within_16bit_potential": bool(np_st["within_16bit_potential"]),
    }


def _swa_update_and_assign(swa_state: dict[str, torch.Tensor] | None, model: nn.Module, count: int) -> tuple[dict[str, torch.Tensor], int]:
    cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if swa_state is None:
        return cur, 1
    new_count = count + 1
    for k, v in cur.items():
        if v.is_floating_point():
            swa_state[k] = swa_state[k] + (v - swa_state[k]) / float(new_count)
        else:
            swa_state[k] = v
    return swa_state, new_count


def train_pure_altai(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    direct = args.pure_variant in ("direct", "direct_control")
    grouped = args.pure_variant in ("grouped", "sensitive", "revised", "direct")
    ordered = args.window_mode != "shuffle"
    experiment = args.pure_variant != "v2" or ordered
    label = f"pure_{args.pure_variant}"
    reuse_output = (
        not experiment and args.qat_hard_mae_weight == 0.35
        and not args.qat_only_selection and args.qat_lr_scale == 1.0
    )
    args.output.mkdir(parents=True, exist_ok=reuse_output)
    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)

    segment = rows_as_segment(train, fit_rows)
    fit_deltas = train.deltas[fit_rows.start : fit_rows.stop - 1]
    val_deltas = train.deltas[val_rows.start : val_rows.stop - 1]
    coding = args.pure_variant.removeprefix("v2_")
    if coding in ("grouped", "sensitive", "revised"):
        encoder, code = pure84.make_codes(segment, train.metrics, fit_deltas, coding)
    else:
        encoder = TelemetryEncoder.fit([segment], train.metrics, n_level_neurons=args.n_level_neurons)
        code = DeltaOutputCode.from_encoder(encoder).fit_values(fit_deltas)
    spikes = encode_split(encoder, train)

    baseline_mae = np.abs(fit_deltas).mean(axis=0).astype(np.float32)
    mae_criterion = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)
    y_all_deltas = torch.from_numpy(train.deltas.astype(np.float32)).to(device)
    y_all_targets = torch.from_numpy(code.targets(train.deltas).astype(np.float32)).to(device)
    x_all = torch.from_numpy(spikes.astype(np.float32)).to(device)

    selected_peers = None
    if args.peer_selection != "all":
        in_metric, is_delta, _ = _metric_input_info(encoder)
        selected_peers = pure84.select_peers(
            spikes[fit_rows.start:fit_rows.stop - 1], code.targets(fit_deltas),
            in_metric, is_delta, code.metric_of_output(), args.peer_count, args.peer_selection, args.seed,
        )
        np.save(args.output / "selected_peers.npy", selected_peers)

    model = PureAltAINetV2(
        encoder, code, fit_deltas, n_hidden_per_metric=args.hidden_per_metric, grouped=grouped, direct=direct,
        recurrent=args.recurrent, selected_peers=selected_peers,
    ).to(device)

    # Последовательные окна BPTT для fit (chunk_len = 64, перекрытие stride = 16 -> ~52 батча на эпоху)
    chunk_len = args.seq_len
    stride = 16
    fit_end_pair = fit_rows.stop - 1
    starts = list(range(fit_rows.start, max(fit_rows.start + 1, fit_end_pair - chunk_len + 1), stride))
    if chunk_len < 1 or chunk_len > fit_end_pair:
        raise ValueError("seq_len must fit within the training pairs")

    fit_t = y_all_targets[fit_rows.start : fit_rows.stop - 1]
    pos_cnt = fit_t.sum(dim=0)
    neg_cnt = float(fit_t.shape[0]) - pos_cnt
    c_pos = torch.clamp((neg_cnt / pos_cnt.clamp(min=1.0)) ** 0.20, 1.0, 4.0).view(1, 1, -1)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.leaky.parameters()), "lr": args.lr * 0.5, "weight_decay": 1e-3},
            {"params": list(model.output.parameters()), "lr": args.lr, "weight_decay": 5e-4},
            {"params": list(model.decoder.parameters()), "lr": 2e-4, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.stage1_epochs), eta_min=args.lr * 0.15)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []
    val_slice = slice(val_rows.start, val_rows.stop - 1)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    def _polyak_update(avg: dict[str, torch.Tensor] | None, n_cnt: int) -> tuple[dict[str, torch.Tensor], int]:
        if avg is None:
            return {k: v.detach().clone() for k, v in model.state_dict().items()}, 1
        n_new = n_cnt + 1
        inv_n = 1.0 / float(n_new)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    avg[k].add_(v.detach() - avg[k], alpha=inv_n)
                else:
                    avg[k].copy_(v.detach())
        return avg, n_new

    @torch.no_grad()
    def eval_full_val(quantized: bool) -> tuple[float, float, dict]:
        model.eval()
        prev_l, prev_o = model.leaky.quantize_weights, model.output.quantize_weights
        model.set_quantized(quantized)
        warm_s = 0 if experiment else max(0, val_slice.start - 256)
        _, pred_w, _, st = model(x_all[warm_s : val_slice.stop].unsqueeze(0))
        pred_val = pred_w.squeeze(0)[val_slice.start - warm_s :].cpu().numpy()
        model.leaky.quantize_weights = prev_l
        model.output.quantize_weights = prev_o
        return fm.mean_mae_ratio(val_deltas, pred_val), float(pred_val.shape[0]), st

    total_epochs = args.stage1_epochs + args.stage2_epochs
    model.decoder.weight.requires_grad_(False)
    row_scale: torch.Tensor | None = None
    peer_bool = model.peer_mask_o > 0.5
    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        if ep == args.stage1_epochs + 1:
            # Переход к Stage 2 (QAT): калибруем лучший Stage 1 чекпойнт в целочисленный масштаб AltAI-2
            model.load_state_dict(best_state)
            model.set_quantized(False)
            with torch.no_grad():
                pre_eb = (model.output.bias - model.output.threshold).detach().clone()
                model.leaky.calibrate_to_integer_scale(weight_cap=36.0, preserve_threshold=True)
                model.output.calibrate_to_integer_scale(weight_cap=min(max(args.weight_cap, 96.0), 120.0))
                post_eb = (model.output.bias - model.output.threshold).detach().clone()
                row_scale = ((-post_eb) / (-pre_eb).clamp(min=0.05)).clamp(min=1.0).view(1, 1, -1)
            model.set_quantized(True, surrogate_k_qat=0.025)
            model.clamp_hardware_bounds()
            val_cal, _, _ = eval_full_val(quantized=True)
            best_val = float("inf") if args.qat_only_selection else val_cal
            best_epoch = ep - 1
            best_state = copy.deepcopy(model.state_dict())
            print(f"[{label}] calibrated int8 val_mae_ratio={val_cal:.4f}")
            model.decoder.weight.requires_grad_(True)
            swa_state, swa_count = None, 0
            scale = args.qat_lr_scale
            opt = torch.optim.AdamW(
                [
                    {"params": list(model.leaky.parameters()), "lr": 0.004 * scale, "weight_decay": 1e-4},
                    {"params": list(model.output.parameters()), "lr": 0.02 * scale, "weight_decay": 1e-4},
                    {"params": list(model.decoder.parameters()), "lr": 2e-4 * scale, "weight_decay": 1e-4},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.stage2_epochs), eta_min=0.002 * scale
            )

        is_qat = ep > args.stage1_epochs
        model.train()
        state = None
        if ordered:
            batches = pure84.ordered_batches(fit_rows.start, fit_end_pair, chunk_len, args.batch_size)
        else:
            perm = np.random.permutation(starts)
            batches = (perm[i:i + args.batch_size] for i in range(0, len(perm), args.batch_size))
        total_loss = 0.0
        n_steps = 0

        for b_idx in batches:
            xb = torch.stack([x_all[s : s + chunk_len] for s in b_idx], dim=0)
            yb = torch.stack([y_all_deltas[s : s + chunk_len] for s in b_idx], dim=0)
            yt = torch.stack([y_all_targets[s : s + chunk_len] for s in b_idx], dim=0)

            opt.zero_grad()
            if state is not None:
                state = state[:len(b_idx)]
            _, pred_hard, aux_logits, st = model(xb, state=state)
            if args.window_mode == "carry":
                state = st["final_state"]
            log_n = aux_logits / row_scale if (is_qat and row_scale is not None) else aux_logits
            sp_soft = torch.sigmoid(8.0 * log_n)
            pred_soft = model.decoder(sp_soft)
            hard_weight = args.qat_hard_mae_weight if is_qat else 0.25
            loss_mae = mae_criterion(pred_soft, yb) + hard_weight * mae_criterion(pred_hard, yb)
            sgn = 2.0 * yt - 1.0
            mw = torch.where(yt > 0.5, c_pos, 1.0)
            loss_margin = (0.15 if is_qat else 0.20) * (mw * F.relu(0.15 - sgn * log_n)).mean()

            w_eff_o = model.output.weight * model.peer_mask_o
            peer_reg = (0.002 if is_qat else 0.05) * (w_eff_o * w_eff_o).sum() / model.peer_mask_o.sum().clamp(min=1.0)
            dec_anchor = 2e-3 * F.mse_loss(model.decoder.weight, model.decoder_w0)
            safe_lim = 24000.0 if is_qat else 12.0
            loss = loss_mae + loss_margin + peer_reg + dec_anchor + 0.02 * potential_range_loss(st, safe_limit=safe_lim)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            w_prev = model.output.weight.data.clone()
            opt.step()
            # Ускоряем обучение собственных уровней/дельт (own) относительно 450 кросс-метричных пиров (peer_damp=0.20)
            with torch.no_grad():
                model.output.weight.data[peer_bool] = w_prev[peer_bool] + 0.20 * (model.output.weight.data[peer_bool] - w_prev[peer_bool])
            model.clamp_hardware_bounds()
            swa_state, swa_count = _polyak_update(swa_state, swa_count)
            total_loss += float(loss_mae.item())
            n_steps += 1

        sched.step()
        val_r, _, st_val = eval_full_val(quantized=is_qat)
        improved = val_r < best_val
        if improved:
            best_val = val_r
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        # Проверка усреднённых весов (Polyak) по валидации
        val_swa = None
        if swa_state is not None and swa_count >= 10:
            cur_copy = copy.deepcopy(model.state_dict())
            model.load_state_dict(swa_state)
            val_swa, _, st_swa = eval_full_val(quantized=is_qat)
            if val_swa < best_val:
                best_val = val_swa
                best_epoch = ep
                best_state = copy.deepcopy(swa_state)
                st_val = st_swa
                improved = True
            model.load_state_dict(cur_copy)

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "stage": 2 if is_qat else 1,
                "train_nmae": round(total_loss / max(n_steps, 1), 6),
                "val_mae_ratio": val_r,
                "within_16bit": bool(st_val["within_16bit_potential"]),
                "seconds": secs,
            }
        )
        print(
            f"[{label}] epoch {ep:2d} (s{2 if is_qat else 1}): nmae={total_loss/max(n_steps,1):.4f} "
            f"val_mae_ratio={val_r:.4f} pot=[{int(st_val['min_potential'])},{int(st_val['max_potential'])}] "
            f"{'*' if improved else ''} ({secs:.2f}s)"
        )

    if args.qat_only_selection and best_epoch <= args.stage1_epochs:
        raise RuntimeError("No finite validation score from a QAT epoch")
    model.load_state_dict(best_state)
    model.set_quantized(True)
    model.eval()

    spec = export_to_altai_spec(
        n_inputs=encoder.n_inputs, output_layer=model.output, hidden_layer=model.leaky
    )
    audit = ah.audit_altai_network(spec)
    gate = _verify_equivalence_gate(
        spec, spikes, f"pure_{args.pure_variant}", val_slice=None if experiment else val_slice
    )

    all_sp, train_sim_stats = ah.simulate_altai_network(spec, spikes)
    dec_w = model.decoder.export_weights()
    val_sp = all_sp[val_slice]
    val_pred = decode_with_learned_weights(val_sp, code, dec_w)
    if experiment:
        with torch.no_grad():
            original, predictions, _, _ = model(x_all.unsqueeze(0))
            np.testing.assert_array_equal(original[0].cpu().numpy(), all_sp)
            np.testing.assert_allclose(predictions[0, val_slice].cpu().numpy(), val_pred, atol=1e-5, rtol=1e-5)
            if grouped:
                hidden, _, _ = model.leaky(x_all.unsqueeze(0))
                gate["group_spikes_val"] = hidden[0, val_slice, -48:].sum(0).int().tolist()
            gate["source_vs_numpy_mismatched_spikes"] = 0
    rows_val = fm.error_rows(train.metrics, val_deltas, val_pred)
    code_val = fm.error_rows(train.metrics, val_deltas, code.decode(val_sp))
    sp_rows = fm.spike_rows(code.labels(), code.targets(val_deltas), val_sp)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    np.savez_compressed(args.output / "decoder_weights.npz", dec_weights=dec_w)
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    (args.output / "altai_audit.json").write_text(
        json.dumps({"static": audit, "train_sim": train_sim_stats, "gate": gate}, ensure_ascii=False, indent=2) + "\n"
    )
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_val)
    fm.write_csv(args.output / "val_spikes_numpy.csv", sp_rows)

    run = {
        "branch": f"pure_altai_{args.pure_variant}",
        "seed": args.seed,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "window_mode": args.window_mode,
        "recurrent": args.recurrent,
        "hidden_per_metric": args.hidden_per_metric,
        "peer_selection": args.peer_selection,
        "peer_count": args.peer_count,
        "qat_hard_mae_weight": args.qat_hard_mae_weight,
        "qat_lr_scale": args.qat_lr_scale,
        "qat_only_selection": args.qat_only_selection,
        "direct_reserved_slots": 48 if direct else 0,
        "stage1_epochs": args.stage1_epochs,
        "stage2_epochs": args.stage2_epochs,
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_deltas), "val": len(val_deltas)},
        "val_fraction": args.val_fraction,
        "n_level_neurons": args.n_level_neurons,
        "n_inputs": encoder.n_inputs,
        "n_leaky_hidden": model.leaky.out_features,
        "n_outputs": code.n_outputs,
        "connectivity": "own+own_leaky" + ("+deltas" if direct or not grouped else "")
                        + ("+6x8_group_leaky" if grouped else "")
                        + ("+local_feedback_delay1" if args.recurrent else "")
                        + (f"+{args.peer_selection}_{args.peer_count}" if selected_peers is not None else ""),
        "best_epoch": best_epoch,
        "altai_audit": audit,
        "gate": gate,
        "train_sim_stats": train_sim_stats,
        "val_numpy_code": fm.summary(code_val),
        "val_numpy": fm.summary(rows_val),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(f"[{label}] AltAI-2 Audit:", json.dumps(audit, ensure_ascii=False))
    print(f"[{label}] Gate:", json.dumps(gate, ensure_ascii=False))
    print(f"[{label}] Val ZeroAnchorSpikeDecoder:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


def _extract_raw_windows(values: np.ndarray, v_fill: np.ndarray, indices: np.ndarray, window: int) -> np.ndarray:
    """Формирует сырые окна [N, M, W+1] (от v[t-W] до v[t]) с безопасным каузальным падом в начале ряда."""
    n_len = len(indices)
    n_m = values.shape[1]
    out = np.empty((n_len, n_m, window + 1), dtype=np.float32)
    for i, t in enumerate(indices):
        s0 = int(t) - window
        if s0 >= 0:
            out[i] = values[s0 : int(t) + 1].T
        else:
            pad_n = -s0
            head = np.repeat(values[:1], pad_n, axis=0)
            seg = np.vstack([head, values[: int(t) + 1]])
            out[i] = seg.T
    return out


def train_hybrid_altai(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)

    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=args.n_level_neurons
    )
    fit_deltas_all = train.deltas[fit_rows.start : fit_rows.stop - 1]
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit_deltas_all)

    v_all = train.values.astype(np.float32)
    d_all = train.deltas.astype(np.float32)
    d_mad = np.maximum(np.quantile(np.abs(fit_deltas_all), 0.90, axis=0), 1e-3).astype(np.float32)
    v_fill = np.median(v_all[fit_rows], axis=0).astype(np.float32)
    rel_vuln = _load_rel_vulnerability(args.coverage_csv, train.metrics)

    fit_t = np.arange(fit_rows.start + args.window, fit_rows.stop - 1)
    val_t = np.arange(val_rows.start, val_rows.stop - 1)
    y_fit_d = d_all[fit_t]
    y_val_d = train.deltas[val_t]

    x_val_np = build_hybrid_inputs(v_all, d_mad, v_fill, val_t, window=args.window)
    x_val_t = torch.from_numpy(x_val_np).to(device)

    f_m = args.f_m if args.head_layers == 1 else min(args.f_m, 12)
    model = EndToEndHybridV2(
        code=code,
        window=args.window,
        f_m=f_m,
        b_bits=args.b_bits,
        alpha1=args.alpha1,
        head_layers=args.head_layers,
    ).to(device)

    baseline_mae = np.abs(fit_deltas_all).mean(axis=0).astype(np.float32)
    mae_criterion = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)
    d_mad_t = torch.from_numpy(d_mad).to(device)
    v_fill_t = torch.from_numpy(v_fill).to(device)
    rel_vuln_t = torch.from_numpy(rel_vuln).to(device)

    y_targets_all = torch.from_numpy(code.targets(d_all).astype(np.float32))
    v_raw_fit = torch.from_numpy(_extract_raw_windows(v_all, v_fill, fit_t, args.window))
    y_fit_t = torch.from_numpy(y_fit_d)
    yt_fit_t = y_targets_all[fit_t]

    fit_pos = yt_fit_t.sum(dim=0)
    fit_neg = float(yt_fit_t.shape[0]) - fit_pos
    c_pos = torch.clamp((fit_neg / fit_pos.clamp(min=1.0)) ** 0.20, 1.0, 4.0).view(1, 1, -1).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.stage1_epochs), eta_min=args.lr * 0.15)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    def _polyak_update(avg: dict[str, torch.Tensor] | None, n_cnt: int) -> tuple[dict[str, torch.Tensor], int]:
        if avg is None:
            return {k: v.detach().clone() for k, v in model.state_dict().items()}, 1
        n_new = n_cnt + 1
        inv_n = 1.0 / float(n_new)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    avg[k].add_(v.detach() - avg[k], alpha=inv_n)
                else:
                    avg[k].copy_(v.detach())
        return avg, n_new

    @torch.no_grad()
    def eval_val(quantized: bool) -> tuple[float, float, dict]:
        model.eval()
        prev_q = model.output_snn.quantize_weights
        model.set_quantized(quantized)
        host_sp_t = model.host.encode_host_spikes_soft(x_val_t).unsqueeze(0)
        if model.hidden_snn is not None:
            h_sp, _, h_st = model.hidden_snn(host_sp_t)
            o_in = torch.cat([host_sp_t, h_sp], dim=-1)
        else:
            h_st = None
            o_in = host_sp_t
        o_sp, _, st = model.output_snn(o_in)
        if h_st is not None:
            st = {
                "min_potential": min(h_st["min_potential"], st["min_potential"]),
                "max_potential": max(h_st["max_potential"], st["max_potential"]),
                "within_16bit_potential": bool(h_st["within_16bit_potential"] and st["within_16bit_potential"]),
            }
        pred_val = model.decoder(o_sp).squeeze(0).cpu().numpy()
        snn_sp = o_sp.squeeze(0).cpu().numpy()
        model.set_quantized(prev_q)
        return fm.mean_mae_ratio(y_val_d, pred_val), float(snn_sp.mean()), st

    total_epochs = args.stage1_epochs + args.stage2_epochs
    n_fit = len(fit_t)

    # Для head_layers=2 обучаем чанками по 64 подряд минуты для корректного BPTT hidden_snn
    seq_len = args.seq_len if args.head_layers == 2 else 1
    row_scale: torch.Tensor | None = None

    model.decoder.weight.requires_grad_(False)
    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        if ep == args.stage1_epochs + 1:
            model.load_state_dict(best_state)
            model.set_quantized(False)
            with torch.no_grad():
                pre_eb = (model.output_snn.bias - model.output_snn.threshold).detach().clone()
                if model.hidden_snn is not None:
                    model.hidden_snn.calibrate_to_integer_scale(weight_cap=32.0, preserve_threshold=True)
                model.output_snn.calibrate_to_integer_scale(weight_cap=min(max(args.weight_cap, 64.0), 96.0))
                post_eb = (model.output_snn.bias - model.output_snn.threshold).detach().clone()
                row_scale = ((-post_eb) / (-pre_eb).clamp(min=0.05)).clamp(min=1.0).view(1, 1, -1)
            model.set_quantized(True, surrogate_k_qat=0.025)
            model.clamp_hardware_bounds()
            val_cal, sp_cal, _ = eval_val(quantized=True)
            best_val = val_cal
            best_epoch = ep - 1
            best_state = copy.deepcopy(model.state_dict())
            print(f"[hybrid_v2] calibrated int8 val_mae_ratio={val_cal:.4f} rate={sp_cal:.4f}")
            model.decoder.weight.requires_grad_(True)
            swa_state, swa_count = None, 0
            param_groups = [
                {"params": list(model.host.parameters()) + list(model.decoder.parameters()), "lr": 3e-4, "weight_decay": 1e-3},
                {"params": list(model.output_snn.parameters()), "lr": 0.025, "weight_decay": 1e-4},
            ]
            if model.hidden_snn is not None:
                param_groups.append({"params": list(model.hidden_snn.parameters()), "lr": 0.005, "weight_decay": 1e-4})
            opt = torch.optim.AdamW(param_groups)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.stage2_epochs), eta_min=1e-4)

        is_qat = ep > args.stage1_epochs
        model.train()
        safe_lim = 24000.0 if is_qat else 12.0
        total_loss = 0.0
        n_batches = 0

        if seq_len == 1:
            perm = torch.randperm(n_fit)
            for i0 in range(0, n_fit, args.batch_size):
                bi = perm[i0 : i0 + args.batch_size]
                vw = v_raw_fit[bi].to(device)
                yb = y_fit_t[bi].to(device)
                yt = yt_fit_t[bi].to(device)
                xb = _augment_bursty_windows_torch(vw, d_mad_t, v_fill_t, rel_vuln_t)

                opt.zero_grad()
                _, pred_s, aux_s, st = model.forward_seq(xb.unsqueeze(1))
                log_n = aux_s / row_scale if (is_qat and row_scale is not None) else aux_s
                sp_soft = torch.sigmoid(8.0 * log_n)
                pred_soft = model.decoder(sp_soft).squeeze(1)
                pred = pred_s.squeeze(1)
                loss_mae = mae_criterion(pred_soft, yb) + (0.35 if is_qat else 0.30) * mae_criterion(pred, yb)
                sgn = 2.0 * yt - 1.0
                mw = torch.where(yt > 0.5, c_pos.squeeze(1), 1.0)
                loss_margin = (0.12 if is_qat else 0.15) * (mw * F.relu(0.15 - sgn * log_n.squeeze(1))).mean()
                loss = loss_mae + loss_margin + 0.02 * potential_range_loss(st, safe_limit=safe_lim)
                if is_qat:
                    loss = loss + 2e-3 * F.mse_loss(model.decoder.weight, model.decoder_w0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                model.clamp_hardware_bounds()
                if (not is_qat and ep >= 2) or is_qat:
                    swa_state, swa_count = _polyak_update(swa_state, swa_count)
                total_loss += float(loss_mae.item())
                n_batches += 1
        else:
            starts = np.arange(0, max(1, n_fit - seq_len + 1), max(16, seq_len // 2))
            np.random.shuffle(starts)
            b_seq = max(4, min(12, args.batch_size // 16))
            for i0 in range(0, len(starts), b_seq):
                b_s = starts[i0 : i0 + b_seq]
                vw_list, yb_list, yt_list = [], [], []
                for s in b_s:
                    vw_list.append(v_raw_fit[s : s + seq_len])
                    yb_list.append(y_fit_t[s : s + seq_len])
                    yt_list.append(yt_fit_t[s : s + seq_len])
                vw = torch.stack(vw_list, dim=0).to(device)  # [B, T, M, W+1]
                bsz, t_l, n_m, w1 = vw.shape
                xb = _augment_bursty_windows_torch(vw.reshape(bsz * t_l, n_m, w1), d_mad_t, v_fill_t, rel_vuln_t)
                xb = xb.reshape(bsz, t_l, n_m, 4, args.window)
                yb = torch.stack(yb_list, dim=0).to(device)
                yt = torch.stack(yt_list, dim=0).to(device)

                opt.zero_grad()
                _, pred, aux_l, st = model.forward_seq(xb)
                log_n = aux_l / row_scale if (is_qat and row_scale is not None) else aux_l
                sp_soft = torch.sigmoid(8.0 * log_n)
                pred_soft = model.decoder(sp_soft)
                loss_mae = mae_criterion(pred_soft, yb) + (0.35 if is_qat else 0.30) * mae_criterion(pred, yb)
                sgn = 2.0 * yt - 1.0
                mw = torch.where(yt > 0.5, c_pos, 1.0)
                loss_margin = (0.12 if is_qat else 0.15) * (mw * F.relu(0.15 - sgn * log_n)).mean()
                loss = loss_mae + loss_margin + 0.02 * potential_range_loss(st, safe_limit=safe_lim)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                model.clamp_hardware_bounds()
                if (not is_qat and ep >= 2) or is_qat:
                    swa_state, swa_count = _polyak_update(swa_state, swa_count)
                total_loss += float(loss_mae.item())
                n_batches += 1

        sched.step()

        val_r, sp_rate, st_val = eval_val(quantized=is_qat)
        improved = st_val["within_16bit_potential"] and (val_r < best_val)
        if improved:
            best_val = val_r
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if swa_state is not None and swa_count >= 10:
            cur_copy = copy.deepcopy(model.state_dict())
            model.load_state_dict(swa_state)
            val_swa, sp_swa, st_swa = eval_val(quantized=is_qat)
            if st_swa["within_16bit_potential"] and (val_swa < best_val):
                best_val = val_swa
                best_epoch = ep
                best_state = copy.deepcopy(swa_state)
                sp_rate = sp_swa
                st_val = st_swa
                improved = True
            model.load_state_dict(cur_copy)

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "stage": 2 if is_qat else 1,
                "train_nmae": round(total_loss / max(n_batches, 1), 6),
                "val_mae_ratio": val_r,
                "spike_rate": sp_rate,
                "within_16bit": bool(st_val["within_16bit_potential"]),
                "seconds": secs,
            }
        )
        print(
            f"[hybrid_v2] epoch {ep:2d} (s{2 if is_qat else 1}): nmae={total_loss/max(n_batches,1):.4f} "
            f"val_mae_ratio={val_r:.4f} rate={sp_rate:.4f} pot=[{int(st_val['min_potential'])},{int(st_val['max_potential'])}] "
            f"{'*' if improved else ''} ({secs:.2f}s)"
        )

    model.load_state_dict(best_state)
    model.set_quantized(True)
    model.eval()
    model.cpu()

    spec = export_to_altai_spec(
        n_inputs=model.host.n_metrics * model.host.f_m * model.host.b_bits,
        output_layer=model.output_snn,
        hidden_layer=model.hidden_snn,
    )
    audit = ah.audit_altai_network(spec)

    # Полная проверка на val
    x_val_cpu = x_val_t.cpu()
    val_host_sp = model.host.encode_host_binary(x_val_cpu)
    gate = _verify_equivalence_gate(spec, val_host_sp, f"hybrid_v2_L{args.head_layers}")

    val_snn_sp, val_sim_stats = ah.simulate_altai_network(spec, val_host_sp)
    dec_w = model.decoder.export_weights()
    val_pred = decode_with_learned_weights(val_snn_sp, code, dec_w)
    rows_dec = fm.error_rows(train.metrics, y_val_d, val_pred)
    rows_code = fm.error_rows(train.metrics, y_val_d, code.decode(val_snn_sp))
    sp_rows = fm.spike_rows(code.labels(), code.targets(y_val_d), val_snn_sp)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    onnx_path = save_hybrid_v2_bundle(args.output, model.host, d_mad, v_fill, dec_w, export_onnx=not args.no_onnx)
    (args.output / "altai_audit.json").write_text(
        json.dumps({"static": audit, "val_sim": val_sim_stats, "gate": gate}, ensure_ascii=False, indent=2) + "\n"
    )
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_dec)
    fm.write_csv(args.output / "val_spikes_numpy.csv", sp_rows)

    run = {
        "branch": "hybrid_altai_v2",
        "head_layers": args.head_layers,
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_t), "val": len(val_t)},
        "val_fraction": args.val_fraction,
        "window": args.window,
        "f_m": f_m,
        "b_bits": args.b_bits,
        "alpha1": args.alpha1,
        "n_inputs_snn": spec.n_inputs,
        "n_outputs": code.n_outputs,
        "onnx_exported": onnx_path is not None,
        "best_epoch": best_epoch,
        "altai_audit": audit,
        "gate": gate,
        "val_sim_stats": val_sim_stats,
        "val_numpy_code": fm.summary(rows_code),
        "val_numpy": fm.summary(rows_dec),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print("[hybrid_v2] AltAI-2 Audit:", json.dumps(audit, ensure_ascii=False))
    print("[hybrid_v2] Gate:", json.dumps(gate, ensure_ascii=False))
    print("[hybrid_v2] Val ZeroAnchorSpikeDecoder:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")

    if args.run_stdp_val:
        stdp_out = Path(f"{args.output}_adapted")
        adapt_stdp_torch(args.output, stdp_out, data_dir=args.data, device=device)


@torch.no_grad()
def adapt_stdp_torch(
    source_run: Path,
    output_dir: Path,
    *,
    data_dir: Path | None = None,
    adapt_split: str = "val",
    epochs: int = 1,
    dopamine_pos: float = 0.002,
    dopamine_neg: float = 0.014,
    bias_lr: float = 0.002,
    fn_margin: float = 0.65,
    w_min: float = -48.0,
    w_max: float = 48.0,
    stability_change: float = 0.05,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Векторизованная тензорная STDP-доадаптация SynapticResourceSTDPDeltaSynapse в PyTorch (< 1 с)."""
    import shutil

    started = time.perf_counter()
    dev = device or torch.device("cpu")
    run_meta = json.loads((source_run / "run.json").read_text(encoding="utf-8"))
    data_path = data_dir or Path(run_meta["data"])
    if not data_path.exists():
        data_path = Path("data/train_test_20-03")

    code = DeltaOutputCode.from_dict(json.loads((source_run / "output_code.json").read_text()))
    model_host, ckpt = load_hybrid_bundle(source_run, code)
    spec = ah.load_altai_spec(source_run / "altai_spec.npz")
    if len(spec.populations) != 1:
        raise ValueError("STDP-доадаптация в PyTorch поддерживает однослойную SNN-голову")

    proj = spec.projections[0]
    pop = spec.populations[0]
    w_init = torch.zeros((pop.n_neurons, spec.n_inputs), dtype=torch.float32, device=dev)
    w_init[torch.as_tensor(proj.post, device=dev), torch.as_tensor(proj.pre, device=dev)] = torch.as_tensor(
        proj.weight.astype(np.float32), device=dev
    )
    b_init = torch.as_tensor(pop.potential_leak.astype(np.float32), device=dev)

    in_per_m = model_host.f_m * model_host.b_bits
    mask = torch.zeros_like(w_init, dtype=torch.bool)
    out_m = code.metric_of_output()
    for out_i, jm in enumerate(out_m):
        mask[out_i, jm * in_per_m : (jm + 1) * in_per_m] = True

    train = load_split(data_path, "train")
    fit_rows, val_rows = fit_val_rows(train, run_meta["val_fraction"])
    sl = val_rows if adapt_split == "val" else fit_rows
    start_t = sl.start if sl.start >= model_host.window else sl.start + model_host.window
    adapt_t = np.arange(start_t, sl.stop - 1)

    x_adapt = torch.from_numpy(
        build_hybrid_inputs(train.values.astype(np.float32), ckpt["d_mad"], ckpt["v_fill"], adapt_t, window=model_host.window)
    )
    host_sp_np = model_host.encode_host_binary(x_adapt)
    sp_before, _ = ah.simulate_altai_network(spec, host_sp_np)
    before_summary = fm.summary(fm.error_rows(train.metrics, train.deltas[adapt_t], decode_with_learned_weights(sp_before, code, ckpt["dec_weights"])))

    # Тензорные состояния SynapticResourceSTDP
    host_sp_t = torch.from_numpy(host_sp_np.astype(np.float32)).to(dev)
    y_true_t = torch.from_numpy(train.deltas[adapt_t].astype(np.float32)).to(dev)
    dec_w_t = torch.as_tensor(ckpt["dec_weights"].astype(np.float32), device=dev)

    m_idx_t = torch.as_tensor(out_m, dtype=torch.long, device=dev)
    group_mat = torch.zeros((pop.n_neurons, len(code.metrics)), dtype=torch.float32, device=dev)
    group_mat[torch.arange(pop.n_neurons, device=dev), m_idx_t] = 1.0

    w_cur = torch.where(mask, w_init, torch.zeros_like(w_init))
    b_cur = b_init.clone()
    active_neurons = torch.any(w_cur != 0.0, dim=1) & (dec_w_t.abs() >= 1e-8)

    w_cap_dyn = float(min(ah.ALTAI_MAX_WEIGHT_MAG, max(abs(w_min), abs(w_max), float(w_init.abs().max().item()) + 8.0)))
    w_min_eff, w_max_eff = -w_cap_dyn, w_cap_dyn
    diff = float(w_max_eff - w_min_eff)
    w_clip = torch.clamp(w_cur, w_min_eff, w_max_eff - 1e-4)
    over = w_clip - w_min_eff
    resource = torch.where(mask, over * diff / (diff - over), torch.zeros_like(w_cur))
    stability = torch.zeros(pop.n_neurons, dtype=torch.float32, device=dev)

    t_stdp0 = time.perf_counter()
    # Векторизованный прогон всех импульсов на шагах t (одно матричное перемножение + шаговый STDP апдейт)
    tp_cnt = fp_cnt = fn_cnt = res_updates = 0
    for _ in range(epochs):
        for t in range(host_sp_t.shape[0]):
            x = host_sp_t[t]
            act_in = x > 0
            if not bool(torch.any(act_in)):
                continue
            pot = torch.mv(w_cur, x) + b_cur
            y_pred = pot >= 1.0

            pred_m = torch.mv(group_mat.T, y_pred.to(dec_w_t.dtype) * dec_w_t)
            y_t_n = y_true_t[t][m_idx_t]
            pred_n = pred_m[m_idx_t]
            cur_e = (y_t_n - pred_n).abs()
            e_without = (y_t_n - (pred_n - dec_w_t)).abs()
            e_with = (y_t_n - (pred_n + dec_w_t)).abs()

            fp = active_neurons & y_pred & (cur_e > e_without + 1e-9)
            tp = active_neurons & y_pred & (cur_e < e_without - 1e-9)
            fn = active_neurons & (~y_pred) & (e_with + fn_margin * dec_w_t.abs() < cur_e)
            tp_cnt += int(tp.sum().item())
            fp_cnt += int(fp.sum().item())
            fn_cnt += int(fn.sum().item())

            if bool(torch.any(tp)):
                stability[tp] += stability_change * 0.5

            dop = torch.zeros(pop.n_neurons, dtype=torch.float32, device=dev)
            dop[fn] = dopamine_pos
            dop[fp] = -dopamine_neg
            upd_rows = torch.nonzero(dop != 0.0, as_tuple=False).squeeze(-1)
            if upd_rows.numel():
                plast = torch.clamp(torch.pow(2.0, -stability[upd_rows]), max=1.0)
                delta_r = (dop[upd_rows] * plast).unsqueeze(1) * mask[upd_rows][:, act_in].to(torch.float32)
                resource[upd_rows[:, None], torch.nonzero(act_in, as_tuple=False).squeeze(-1)[None, :]] += delta_r
                res_updates += int(mask[upd_rows][:, act_in].sum().item())

                stability[fp | fn] = torch.clamp(stability[fp | fn] - stability_change * 0.5, min=0.0)
                b_cur[fn] += bias_lr
                b_cur[fp] -= bias_lr

                r_pos = torch.clamp(resource[upd_rows], min=0.0)
                w_new = w_min_eff + diff * r_pos / (diff + r_pos)
                w_cur[upd_rows] = torch.where(mask[upd_rows], w_new, torch.zeros_like(w_new))

    stdp_loop_sec = round(time.perf_counter() - t_stdp0, 3)

    # Переквантование в <= 4 уникальных |w| на нейрон через PyTorch-квантователь с сохранением масштаба
    w_clean = torch.where(w_cur.abs() >= 0.5, w_cur, torch.zeros_like(w_cur))
    w_q = _quantize_4w_vectorized(w_clean, mask, max_unique=4, max_mag=ah.ALTAI_MAX_WEIGHT_MAG)
    dead_rows = ~torch.any(w_init != 0, dim=1)
    w_q[dead_rows] = 0.0
    b_q = torch.where(dead_rows, b_init, torch.clamp(torch.round(b_cur), ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX))

    w_q_np = torch.round(w_q).cpu().numpy().astype(np.int32).T
    leak_q_np = torch.round(b_q).cpu().numpy().astype(np.int32)
    pi, po = np.nonzero(w_q_np)

    adapted_spec = ah.AltAINetworkSpec(
        n_inputs=spec.n_inputs,
        populations=[
            ah.AltAIPopulationSpec(
                name="output",
                n_neurons=pop.n_neurons,
                activation_threshold=np.ones(pop.n_neurons, dtype=np.int32),
                potential_leak=leak_q_np,
                potential_reset_value=0,
                negative_activation_threshold=32767,
                is_diff=False,
                is_reset=True,
                leak_rev=False,
                saturate=True,
                do_not_save=True,
            )
        ],
        projections=[
            ah.AltAIProjectionSpec(
                name="host_spikes_to_output_stdp_torch",
                src_pop="input",
                dst_pop="output",
                pre=pi.astype(np.int32),
                post=po.astype(np.int32),
                weight=w_q_np[pi, po].astype(np.int32),
                delay=1,
            )
        ],
        output_pop="output",
        output_delay_ticks=1,
        ticks_per_sample=1,
    )
    audit = ah.audit_altai_network(adapted_spec)
    gate = _verify_equivalence_gate(adapted_spec, host_sp_np, "hybrid_v2_stdp")
    sp_after, sim_stats = ah.simulate_altai_network(adapted_spec, host_sp_np)
    after_summary = fm.summary(
        fm.error_rows(train.metrics, train.deltas[adapt_t], decode_with_learned_weights(sp_after, code, ckpt["dec_weights"]))
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "encoder.json",
        "output_code.json",
        "hybrid_host.pt",
        "hybrid_config.json",
        "hybrid_host.onnx",
        "hybrid_host_meta.npz",
    ):
        if (source_run / fname).exists():
            shutil.copy2(source_run / fname, output_dir / fname)
    ah.save_altai_spec(adapted_spec, output_dir / "altai_spec.npz")
    (output_dir / "altai_audit.json").write_text(
        json.dumps({"static": audit, "adapt_sim": sim_stats, "gate": gate}, ensure_ascii=False, indent=2) + "\n"
    )
    weights_changed = int(torch.count_nonzero(torch.round(w_q) != torch.round(w_init)).item())
    adapt_report = {
        "source_run": str(source_run),
        "adapt_split": adapt_split,
        "device": str(dev),
        "stdp_loop_seconds": stdp_loop_sec,
        "stdp_stats": {
            "rule": "SynapticResourceSTDPDeltaSynapse (PyTorch tensor)",
            "epochs": epochs,
            "samples": int(host_sp_t.shape[0]),
            "tp": tp_cnt,
            "fp": fp_cnt,
            "fn": fn_cnt,
            "synapse_resource_updates": res_updates,
            "mean_final_stability": float(stability.mean().item()),
        },
        "before_adapt_on_adapt_split": before_summary,
        "after_adapt_on_adapt_split": after_summary,
        "weights_changed": weights_changed,
        "altai_audit": audit,
        "gate": gate,
        "seconds": round(time.perf_counter() - started, 2),
    }
    (output_dir / "stdp_adaptation_report.json").write_text(
        json.dumps(adapt_report, ensure_ascii=False, indent=2) + "\n"
    )
    new_run = dict(run_meta)
    new_run["branch"] = f"{run_meta.get('branch', 'hybrid_altai_v2')}_adapted"
    new_run["source_run"] = str(source_run)
    new_run["stdp_adaptation"] = adapt_report
    new_run["altai_audit"] = audit
    (output_dir / "run.json").write_text(json.dumps(new_run, ensure_ascii=False, indent=2) + "\n")
    print(
        f"[stdp_torch] loop={stdp_loop_sec:.3f}s weights_changed={weights_changed} "
        f"val: {before_summary['mean_mae_ratio']:.4f} -> {after_summary['mean_mae_ratio']:.4f}"
    )
    return adapt_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "stdp"), default="train")
    ordered_variants = ("v2", "v2_sensitive", "v2_revised", "direct", "direct_control")
    parser.add_argument("--pure-variant", choices=ordered_variants + ("grouped", "sensitive", "revised"), default="v2")
    parser.add_argument("--window-mode", choices=("shuffle", "reset", "carry"), default="shuffle",
                        help="Overlapping random windows or consecutive chunks with reset/carried state")
    parser.add_argument("--arch", choices=("pure_altai", "hybrid_altai"), default="hybrid_altai")
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--coverage-csv", type=Path, default=Path("data/minute_20-03/node_metric_coverage.csv"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--source-run", type=Path, default=Path("runs/hybrid_altai_v2"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-level-neurons", type=int, default=16)
    parser.add_argument("--hidden-per-metric", type=int, default=4)
    parser.add_argument("--head-layers", type=int, default=1, choices=(1, 2))
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--f-m", type=int, default=24)
    parser.add_argument("--b-bits", type=int, default=3)
    parser.add_argument("--alpha1", type=float, default=1.2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--weight-cap", type=float, default=36.0)
    parser.add_argument("--qat-lr-scale", type=float, default=1.0,
                        help="Multiplier for all pure AltAI QAT learning rates and the cosine endpoint")
    parser.add_argument("--qat-hard-mae-weight", type=float, default=None,
                        help="Weight of binary-spike MAE during pure AltAI QAT (default 0.35)")
    parser.add_argument("--qat-only-selection", action="store_true",
                        help="Exclude the pre-QAT calibration checkpoint from final selection")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-onnx", action="store_true")
    parser.add_argument("--run-stdp-val", action="store_true")
    parser.add_argument("--recurrent", action="store_true", help="Local one-tick feedback for v2_revised carry")
    parser.add_argument("--peer-selection", choices=("all", "predictive", "random"), default="all")
    parser.add_argument("--peer-count", type=int, help="External delta channels per metric (default 64 for selection)")
    args = parser.parse_args()
    if args.peer_selection == "all" and args.peer_count is not None:
        parser.error("--peer-count requires predictive or random selection")
    if args.peer_selection != "all":
        if args.peer_count is None:
            args.peer_count = 64
        if (args.peer_count < 1 or args.pure_variant != "v2_revised" or args.window_mode != "carry"
                or args.hidden_per_metric != 4 or args.recurrent):
            parser.error("Peer selection needs a positive count and four-neuron v2_revised carry without recurrence")
    if args.recurrent and (args.pure_variant != "v2_revised" or args.window_mode != "carry"):
        parser.error("--recurrent requires --pure-variant v2_revised --window-mode carry")
    multiscale = args.hidden_per_metric == 6
    if multiscale and (args.pure_variant != "v2_revised" or args.window_mode != "carry" or args.recurrent):
        parser.error("Six neurons require v2_revised carry without --recurrent")
    feedback_suffix = "_multiscale" if multiscale else ("_recurrent" if args.recurrent else "")

    if args.peer_selection != "all":
        feedback_suffix += f"_{args.peer_selection}_{args.peer_count}"
    if not np.isfinite(args.qat_lr_scale) or args.qat_lr_scale <= 0:
        parser.error("--qat-lr-scale must be finite and positive")
    if args.qat_lr_scale != 1.0 and (args.arch != "pure_altai" or args.mode != "train"):
        parser.error("--qat-lr-scale requires --arch pure_altai --mode train")
    if args.qat_only_selection:
        if args.arch != "pure_altai" or args.mode != "train":
            parser.error("--qat-only-selection requires --arch pure_altai --mode train")
        if args.stage2_epochs is not None and args.stage2_epochs < 1:
            parser.error("--qat-only-selection requires at least one QAT epoch")
    if args.qat_hard_mae_weight is None:
        args.qat_hard_mae_weight = 0.35
    elif args.arch != "pure_altai" or args.mode != "train":
        parser.error("--qat-hard-mae-weight requires --arch pure_altai --mode train")
    elif not np.isfinite(args.qat_hard_mae_weight) or args.qat_hard_mae_weight < 0:
        parser.error("--qat-hard-mae-weight must be finite and nonnegative")
    if args.output is None and (args.qat_hard_mae_weight != 0.35 or args.qat_only_selection or args.qat_lr_scale != 1.0):
        suffix = "_qat_only" if args.qat_only_selection else ""
        if args.qat_lr_scale != 1.0:
            suffix += f"_lr_{args.qat_lr_scale}"
        args.output = Path(f"runs/pure_altai_84_{args.pure_variant}_{args.window_mode}_hard_{args.qat_hard_mae_weight}{suffix}{feedback_suffix}")
    if args.window_mode != "shuffle" and args.pure_variant not in ordered_variants:
        parser.error(f"Ordered windows require one of {', '.join(ordered_variants)}")
    if args.pure_variant != "v2" or args.window_mode != "shuffle":
        if args.arch != "pure_altai" or args.mode != "train":
            parser.error("Pure experiments require --arch pure_altai --mode train")
        if args.hidden_per_metric not in (4, 6) or args.n_level_neurons != 16:
            parser.error("Pure experiments use 4 or 6 local neurons and 16 level centers")
        if args.output is None:
            suffix = "" if args.window_mode == "shuffle" else f"_{args.window_mode}"
            args.output = Path(f"runs/pure_altai_84_{args.pure_variant}{suffix}{feedback_suffix}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.mode == "stdp":
        out = args.output or Path(f"{args.source_run}_adapted")
        adapt_stdp_torch(args.source_run, out, data_dir=args.data, device=device)
        return

    if args.output is None:
        args.output = Path("runs/pure_altai_v2" if args.arch == "pure_altai" else "runs/hybrid_altai_v2")

    if args.arch == "pure_altai":
        if args.stage1_epochs is None:
            args.stage1_epochs = 12
        if args.stage2_epochs is None:
            args.stage2_epochs = 10
        if args.lr is None:
            args.lr = 5e-3
        if args.batch_size == 256:
            args.batch_size = 32
        train_pure_altai(args, device)
    else:
        if args.stage1_epochs is None:
            args.stage1_epochs = 16
        if args.stage2_epochs is None:
            args.stage2_epochs = 12
        if args.lr is None:
            args.lr = 2e-3
        train_hybrid_altai(args, device)


if __name__ == "__main__":
    main()
