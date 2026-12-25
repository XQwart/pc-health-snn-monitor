"""Аппаратно-осведомлённые (HAT) модули PyTorch для нейронов AltAILIF «Алтай-2».

Обеспечивает:
1. AltAIWeight4QuantSTE — понейронный 4-уровневый STE-квантователь весов |w| в целые [1..255]
   с сохранением знака и разреженной маски связности.
2. AltAIBiasQuantSTE / AltAIThresholdQuantSTE — STE-квантование potential_leak [-16384, 16383]
   и порога >= 1.
3. SurrogateSpike — пороговая функция Хевисайда в forward и fast-sigmoid 1/(1 + k|u|)^2 в backward.
4. AltAILIFLayer — точная потактовая динамика AltAILIF (leak_rev, saturate, is_diff, is_reset,
   do_not_save, буфер задержек delay >= 1, контроль int16 потенциала [-32768, 32767]).
5. Двусторонняя конверсия с AltAINetworkSpec из src/altai_hardware.py и побитовая сверка с KNP.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import altai_hardware as ah


def _quantize_4w_vectorized(
    weight: torch.Tensor,
    mask: torch.Tensor | None,
    max_unique: int = ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
    max_mag: int = ah.ALTAI_MAX_WEIGHT_MAG,
    n_iters: int = 8,
) -> torch.Tensor:
    """Понейронная проекция весов в <= max_unique целых магнитуд [1..max_mag] без Python-цикла."""
    w = weight * mask.to(weight.dtype) if mask is not None else weight
    if w.numel() == 0:
        return w

    ab = w.abs()
    n_out, n_in = w.shape
    max_mag_f = float(max_mag)

    # Быстрый путь: если округлённые веса (|w| >= 0.5) уже укладываются в [1..max_mag] и <= max_unique
    # уникальных |w|, сохраняем точные округлённые значения (гарантия побитовой сохранности и для QAT, и для STDP).
    pos_mask = ab >= 0.5
    ab_pos_r = torch.clamp(torch.round(torch.where(pos_mask, ab, torch.zeros_like(ab))), 0.0, max_mag_f)
    ab_pos_sort = torch.sort(ab_pos_r, dim=1).values
    if n_in > 1:
        transitions = (ab_pos_sort[:, 1:] != ab_pos_sort[:, :-1]) & (ab_pos_sort[:, :-1] > 0)
        n_uniq_pos = transitions.sum(dim=1) + (ab_pos_sort[:, -1] > 0).long()
    else:
        n_uniq_pos = (ab_pos_sort[:, 0] > 0).long()
    keep_exact = (n_uniq_pos <= max_unique) & (ab.max(dim=1).values <= max_mag_f + 0.5)
    w_exact = torch.sign(w) * ab_pos_r
    if mask is not None:
        w_exact = w_exact * mask.to(w.dtype)
    if bool(torch.all(keep_exact)):
        return w_exact

    # Инициализация центров квантилями по активным (|w| >= 0.5) весам каждой строки
    ab_nan = torch.where(pos_mask, ab, torch.full_like(ab, float("nan")))
    qs = torch.linspace(0.15, 0.95, max_unique, device=w.device, dtype=w.dtype)
    q_vals = torch.nanquantile(ab_nan, qs, dim=1).T  # (n_out, max_unique)
    # Если строка вся < 0.5, nanquantile вернёт NaN — заменяем безопасной 1.0 (веса всё равно занулятся)
    centers = torch.clamp(torch.round(torch.nan_to_num(q_vals, nan=1.0)), 1.0, max_mag_f)

    # Векторизованный 1D k-means на n_iters шагов (слот 0 = 0.0 для околонулевых весов)
    zeros_col = torch.zeros((n_out, 1), device=w.device, dtype=w.dtype)
    for _ in range(n_iters):
        cand = torch.cat([zeros_col, centers], dim=1)  # (n_out, K + 1)
        assign = torch.argmin(torch.abs(ab.unsqueeze(-1) - cand.unsqueeze(1)), dim=-1)  # (n_out, n_in)

        sums = torch.zeros((n_out, max_unique + 1), device=w.device, dtype=w.dtype)
        cnts = torch.zeros((n_out, max_unique + 1), device=w.device, dtype=w.dtype)
        sums.scatter_add_(1, assign, ab)
        cnts.scatter_add_(1, assign, torch.ones_like(ab))

        c_cnt = cnts[:, 1:]
        c_sum = sums[:, 1:]
        updated = torch.clamp(torch.round(c_sum / c_cnt.clamp(min=1.0)), 1.0, max_mag_f)
        new_centers = torch.where(c_cnt > 0, updated, centers)
        if bool(torch.equal(new_centers, centers)):
            break
        centers = new_centers

    cand = torch.cat([zeros_col, centers], dim=1)
    assign = torch.argmin(torch.abs(ab.unsqueeze(-1) - cand.unsqueeze(1)), dim=-1)
    mag_q = torch.gather(cand, 1, assign)
    mag_q = torch.where(pos_mask, mag_q, zeros_col.expand_as(ab))
    w_q = torch.sign(w) * mag_q
    if mask is not None:
        w_q = w_q * mask.to(w_q.dtype)

    if bool(torch.any(keep_exact)):
        w_q = torch.where(keep_exact.unsqueeze(1), w_exact, w_q)
    return w_q


class AltAIWeight4QuantSTE(torch.autograd.Function):
    """STE-квантователь весов синапсов в <= 4 уникальных целых магнитуды [1..255] со знаком."""

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        mask: torch.Tensor | None = None,
        max_unique: int = ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        max_mag: int = ah.ALTAI_MAX_WEIGHT_MAG,
    ) -> torch.Tensor:
        with torch.no_grad():
            in_range = weight.abs() <= (float(max_mag) + 0.5)
            w_q = _quantize_4w_vectorized(weight.detach(), mask, max_unique=max_unique, max_mag=max_mag)
        ctx.save_for_backward(in_range, mask if mask is not None else torch.tensor([], dtype=torch.bool))
        ctx.has_mask = mask is not None
        return w_q

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        in_range, mask_saved = ctx.saved_tensors
        grad_w = grad_output * in_range.to(grad_output.dtype)
        if ctx.has_mask:
            grad_w = grad_w * mask_saved.to(grad_output.dtype)
        return grad_w, None, None, None


class AltAIBiasQuantSTE(torch.autograd.Function):
    """STE-квантователь смещения potential_leak в целый диапазон [-16384, 16383]."""

    @staticmethod
    def forward(
        ctx,
        bias: torch.Tensor,
        min_val: int = ah.ALTAI_BIAS_MIN,
        max_val: int = ah.ALTAI_BIAS_MAX,
    ) -> torch.Tensor:
        in_range = (bias >= float(min_val) - 0.5) & (bias <= float(max_val) + 0.5)
        ctx.save_for_backward(in_range)
        return torch.round(torch.clamp(bias, float(min_val), float(max_val)))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (in_range,) = ctx.saved_tensors
        return grad_output * in_range.to(grad_output.dtype), None, None


class AltAIThresholdQuantSTE(torch.autograd.Function):
    """STE-квантователь порога активации в целый диапазон [1, 65535]."""

    @staticmethod
    def forward(ctx, threshold: torch.Tensor, min_val: int = 1, max_val: int = 65535) -> torch.Tensor:
        in_range = (threshold >= float(min_val) - 0.5) & (threshold <= float(max_val) + 0.5)
        ctx.save_for_backward(in_range)
        return torch.round(torch.clamp(threshold, float(min_val), float(max_val)))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (in_range,) = ctx.saved_tensors
        return grad_output * in_range.to(grad_output.dtype), None, None


class SurrogateSpike(torch.autograd.Function):
    """Спайк Хевисайда в forward (u - thr >= 0) и fast-sigmoid 1/(1 + k*|u|)^2 в backward."""

    @staticmethod
    def forward(ctx, membrane_minus_thr: torch.Tensor, k: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(membrane_minus_thr)
        ctx.k = float(k)
        return (membrane_minus_thr >= 0).to(membrane_minus_thr.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (diff,) = ctx.saved_tensors
        surr = 1.0 / torch.square(1.0 + ctx.k * torch.abs(diff))
        return grad_output * surr, None


class AltAILIFLayer(nn.Module):
    """Дифференцируемый слой нейронов AltAILIF с точной int16-совместимой динамикой."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        threshold: float | torch.Tensor = 16.0,
        leak_rev: bool = True,
        saturate: bool = True,
        do_not_save: bool = False,
        delay: int = 1,
        connectivity_mask: torch.Tensor | None = None,
        quantize_weights: bool = True,
        *,
        surrogate_k: float = 2.0,
        learn_threshold: bool = False,
        bias_init: float = 0.0,
        potential_reset_value: int = 0,
        negative_activation_threshold: int = 32767,
        is_diff: bool = False,
        is_reset: bool = True,
        max_unique_weights: int = ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        max_weight_mag: int = ah.ALTAI_MAX_WEIGHT_MAG,
        apply_delay_shift: bool = False,
        pre_idle_ticks: int = 0,
        recurrent: bool = False,
    ) -> None:
        super().__init__()
        if delay < 1:
            raise ValueError("delay должен быть >= 1")
        if pre_idle_ticks < 0:
            raise ValueError("pre_idle_ticks должен быть >= 0")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.leak_rev = bool(leak_rev)
        self.saturate = bool(saturate)
        self.do_not_save = bool(do_not_save)
        self.delay = int(delay)
        self.quantize_weights = bool(quantize_weights)
        self.surrogate_k = float(surrogate_k)
        self.learn_threshold = bool(learn_threshold)
        self.potential_reset_value = int(potential_reset_value)
        self.negative_activation_threshold = int(negative_activation_threshold)
        self.is_diff = bool(is_diff)
        self.is_reset = bool(is_reset)
        self.max_unique_weights = int(max_unique_weights)
        self.max_weight_mag = int(max_weight_mag)
        self.apply_delay_shift = bool(apply_delay_shift)
        self.pre_idle_ticks = int(pre_idle_ticks)
        self.recurrent = recurrent
        if recurrent and (do_not_save or in_features <= out_features):
            raise ValueError("Recurrent layers require state and external input columns")

        if connectivity_mask is not None:
            m = torch.as_tensor(connectivity_mask, dtype=torch.bool)
            if m.shape != (self.out_features, self.in_features):
                raise ValueError(f"Ожидалась маска формы {(self.out_features, self.in_features)}, получено {m.shape}")
            self.register_buffer("connectivity_mask", m)
        else:
            self.register_buffer("connectivity_mask", None)

        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.connectivity_mask is not None:
            with torch.no_grad():
                self.weight.mul_(self.connectivity_mask.to(self.weight.dtype))

        self.bias = nn.Parameter(torch.full((self.out_features,), float(bias_init)))

        thr_t = torch.as_tensor(threshold, dtype=torch.float32)
        if thr_t.ndim == 0:
            thr_t = torch.full((self.out_features,), float(thr_t.item()), dtype=torch.float32)
        elif thr_t.shape != (self.out_features,):
            raise ValueError(f"Ожидался threshold формы ({self.out_features},), получено {thr_t.shape}")
        if self.learn_threshold:
            self.threshold = nn.Parameter(thr_t.clone())
        else:
            self.register_buffer("threshold", thr_t.clone())

    def effective_params(self, quantized: bool | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (W, potential_leak, activation_threshold) с учётом маски и QAT-режима."""
        q_flag = self.quantize_weights if quantized is None else bool(quantized)
        mask = self.connectivity_mask
        if q_flag:
            w = AltAIWeight4QuantSTE.apply(self.weight, mask, self.max_unique_weights, self.max_weight_mag)
            leak = AltAIBiasQuantSTE.apply(self.bias, ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX)
            thr = AltAIThresholdQuantSTE.apply(self.threshold, 1, 65535) if self.learn_threshold else torch.round(torch.clamp(self.threshold, 1.0, 65535.0))
            return w, leak, thr
        w = self.weight * mask.to(self.weight.dtype) if mask is not None else self.weight
        thr = torch.clamp(self.threshold, min=1.0 if not self.training else 0.05)
        return w, self.bias, thr

    @torch.no_grad()
    def calibrate_to_integer_scale(self, weight_cap: float = 36.0, preserve_threshold: bool = False) -> None:
        """Переводит непрерывные веса Stage 1 в целочисленный масштаб AltAI-2 (Stage 2 QAT)."""
        mask = self.connectivity_mask
        w = self.weight * mask.to(self.weight.dtype) if mask is not None else self.weight
        mx = w.abs().max(dim=1).values
        scale = torch.where(mx > 1e-4, float(weight_cap) / mx.clamp(min=0.05), torch.ones_like(mx))

        if not preserve_threshold and self.do_not_save and not self.learn_threshold:
            # В Stage 1 условие спайка: drive + bias >= threshold  <=>  drive + (bias - threshold) >= 0.
            # При threshold=1.0 в AltAI-2: leak_q = round((bias - threshold) * scale) + 1.
            # Ограничиваем bias масштаб <= 1500, чтобы потенциал оставался с запасом внутри int16 [-32768, 32767].
            eff_bias = self.bias - self.threshold
            b_abs = eff_bias.abs()
            scale = torch.where(b_abs * scale > 1500.0, 1500.0 / b_abs.clamp(min=1e-8), scale)
            w_scaled = torch.where((mx > 1e-4).unsqueeze(1), w * scale.unsqueeze(1), torch.zeros_like(w))
            leak_new = torch.where(
                mx > 1e-4,
                torch.round(eff_bias * scale) + 1.0,
                torch.where(eff_bias >= 0.0, torch.ones_like(eff_bias), torch.full_like(eff_bias, -100.0)),
            )
            self.weight.copy_(w_scaled)
            self.bias.copy_(torch.clamp(leak_new, ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX))
            self.threshold.fill_(1.0)
        else:
            # Для накопительных нейронов (do_not_save=False) ограничиваем утечку и порог безопасным диапазоном
            b_abs = self.bias.abs()
            t_abs = self.threshold.abs()
            scale = torch.where(b_abs * scale > 32.0, 32.0 / b_abs.clamp(min=1e-8), scale)
            scale = torch.where(t_abs * scale > 128.0, 128.0 / t_abs.clamp(min=1e-8), scale)
            w_scaled = torch.where((mx > 1e-4).unsqueeze(1), w * scale.unsqueeze(1), torch.zeros_like(w))
            self.weight.copy_(w_scaled)
            leak_cap_max = -1.0 if self.leak_rev else float(ah.ALTAI_BIAS_MAX)
            self.bias.copy_(torch.clamp(torch.round(self.bias * scale), ah.ALTAI_BIAS_MIN, leak_cap_max))
            self.threshold.copy_(torch.clamp(torch.round(self.threshold * scale), 1.0, 65535.0))
            if self.negative_activation_threshold < 32767:
                # Безопасный аппаратный предел отрицательного насыщения в AltAI-2 (с запасом до -32768)
                self.negative_activation_threshold = min(16000, max(256, int(round(float(self.negative_activation_threshold) * float(scale.max().item())))))

    def _apply_step_delay(self, x_seq: torch.Tensor) -> torch.Tensor:
        if not self.apply_delay_shift or self.delay <= 1:
            return x_seq
        shift = self.delay - 1
        t_len = x_seq.shape[1]
        if shift >= t_len:
            return torch.zeros_like(x_seq)
        pad = torch.zeros(x_seq.shape[0], shift, x_seq.shape[2], device=x_seq.device, dtype=x_seq.dtype)
        return torch.cat([pad, x_seq[:, : t_len - shift, :]], dim=1)

    def _step_reset_float(self, p: torch.Tensor, sp_rst: torch.Tensor, thr_v: torch.Tensor, neg_thr: float) -> torch.Tensor:
        if self.is_diff:
            p = p - thr_v * sp_rst
        if self.is_reset:
            p = p * (1.0 - sp_rst) + float(self.potential_reset_value) * sp_rst
        if self.saturate or self.is_reset or self.is_diff:
            sp_no_reset = ~((sp_rst >= 0.5) if self.is_reset else torch.zeros_like(sp_rst, dtype=torch.bool))
            neg_hit = (p <= -neg_thr) & sp_no_reset
            if self.saturate:
                p = torch.where(neg_hit, -neg_thr, p)
            elif self.is_reset:
                p = torch.where(neg_hit, float(-self.potential_reset_value), p)
            elif self.is_diff:
                p = torch.where(neg_hit, p + neg_thr, p)
        return p

    def _step_reset_int(self, p: torch.Tensor, sp: torch.Tensor, thr_v: torch.Tensor) -> torch.Tensor:
        if self.is_diff and bool(torch.any(sp)):
            p[sp] -= thr_v.expand_as(p)[sp]
        if self.is_reset:
            p = torch.where(sp, self.potential_reset_value, p)
        neg_mask = (p <= -self.negative_activation_threshold) & (~(sp & self.is_reset))
        if bool(torch.any(neg_mask)):
            if self.saturate:
                p = torch.where(neg_mask, -self.negative_activation_threshold, p)
            elif self.is_reset:
                p = torch.where(neg_mask, -self.potential_reset_value, p)
            elif self.is_diff:
                p = torch.where(neg_mask, p + self.negative_activation_threshold, p)
        return p

    def forward(
        self,
        x_seq: torch.Tensor,
        state: torch.Tensor | None = None,
        *,
        precomputed_drive: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Прямой потактовый проход по [B, T, in_features] -> (spikes_seq, final_state, stats)."""
        bsz, t_len, _ = x_seq.shape
        x_eff = self._apply_step_delay(x_seq)
        w_eff, leak_eff, thr_eff = self.effective_params()

        # Joint quantization covers external inputs and one-tick feedback.
        # Carry both post-reset potential and the last spike across chunks.
        feedback = prev = None
        if self.recurrent:
            w_eff, feedback = w_eff.split([x_eff.shape[-1], self.out_features], dim=1)
            if state is None:
                prev = x_eff.new_zeros((bsz, self.out_features))
            else:
                state, prev = state.to(x_eff).split(self.out_features, dim=1)

        # Точный детерминированный int64-проход в eval() при квантованных весах
        exact_int_eval = (not self.training) and self.quantize_weights and (precomputed_drive is None)
        if exact_int_eval:
            return self._forward_exact_int(x_eff, state, w_eff, leak_eff, thr_eff, feedback, prev)

        drive = torch.matmul(x_eff, w_eff.T)
        if precomputed_drive is not None:
            drive = drive + precomputed_drive

        if self.do_not_save:
            # Без переноса потенциала между тиками — полностью векторизованно по T
            p_pre = drive + float(self.potential_reset_value)
            if self.leak_rev:
                sign = torch.where(p_pre < 0, -1.0, 1.0)
                p_leak = p_pre + leak_eff.view(1, 1, -1) * sign
            else:
                p_leak = p_pre + leak_eff.view(1, 1, -1)

            spikes = SurrogateSpike.apply(p_leak - thr_eff.view(1, 1, -1), self.surrogate_k)

            # Обновляем финальное состояние на последнем тике для консистентности API
            p_end = p_leak[:, -1, :]
            sp_end = spikes[:, -1, :]
            if self.is_diff:
                p_end = p_end - thr_eff.view(1, -1) * sp_end
            if self.is_reset:
                p_end = p_end * (1.0 - sp_end) + float(self.potential_reset_value) * sp_end
            neg_thr = float(self.negative_activation_threshold)
            if self.saturate:
                p_end = torch.where((p_end <= -neg_thr) & (~((sp_end > 0.5) & self.is_reset)), -neg_thr, p_end)

            max_abs_tensor = torch.maximum(p_pre.abs().max(), p_leak.abs().max())
            with torch.no_grad():
                min_pot = float(min(p_pre.min().item(), p_leak.min().item(), 0.0))
                max_pot = float(max(p_pre.max().item(), p_leak.max().item(), 0.0))
            return spikes, p_end, {
                "min_potential": min_pot,
                "max_potential": max_pot,
                "within_16bit_potential": (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX),
                "max_abs_membrane": float(max(abs(min_pot), abs(max_pot))),
                "max_abs_tensor": max_abs_tensor,
            }

        # Накопительная динамика (do_not_save=False) с BPTT по времени t = 0..T-1
        p = (
            torch.zeros((bsz, self.out_features), device=x_eff.device, dtype=x_eff.dtype)
            if state is None
            else state.to(device=x_eff.device, dtype=x_eff.dtype)
        )
        leak_v = leak_eff.view(1, -1)
        thr_v = thr_eff.view(1, -1)
        neg_thr = float(self.negative_activation_threshold)
        sp_list: list[torch.Tensor] = []
        min_pot_t = torch.zeros((), device=x_eff.device, dtype=x_eff.dtype)
        max_pot_t = torch.zeros((), device=x_eff.device, dtype=x_eff.dtype)
        max_abs_t = torch.zeros((), device=x_eff.device, dtype=x_eff.dtype)

        for _ in range(self.pre_idle_ticks if state is None else 0):
            if feedback is not None:
                p = p + prev @ feedback.T
            p = p + (leak_v * torch.where(p < 0, -1.0, 1.0) if self.leak_rev else leak_v)
            sp0 = (p >= thr_v).to(p.dtype)
            p = self._step_reset_float(p, sp0, thr_v, neg_thr)

            if feedback is not None:
                prev = sp0

        for t in range(t_len):
            p = p + drive[:, t, :]
            if feedback is not None:
                p = p + prev @ feedback.T
            max_abs_t = torch.maximum(max_abs_t, p.abs().max())
            with torch.no_grad():
                min_pot_t = torch.minimum(min_pot_t, p.min())
                max_pot_t = torch.maximum(max_pot_t, p.max())

            p = p + (leak_v * torch.where(p < 0, -1.0, 1.0) if self.leak_rev else leak_v)
            max_abs_t = torch.maximum(max_abs_t, p.abs().max())
            with torch.no_grad():
                min_pot_t = torch.minimum(min_pot_t, p.min())
                max_pot_t = torch.maximum(max_pot_t, p.max())

            sp = SurrogateSpike.apply(p - thr_v, self.surrogate_k)
            if feedback is not None:
                # Integer-scale feedback can amplify surrogate gradients across
                # many ticks. Keep gradients to feedback weights and membrane.
                prev = sp.detach() if self.quantize_weights else sp
            sp_list.append(sp)
            # Отцепляем градиент в ветке сброса (detach_reset), иначе матрица Якоби
            # d(p*(1-sp))/dp = -p*d(sp)/dp взрывается по T шагам BPTT в целочисленном масштабе.
            p = self._step_reset_float(p, sp.detach(), thr_v, neg_thr)

        spikes_seq = torch.stack(sp_list, dim=1)
        min_pot = float(min_pot_t.item())
        max_pot = float(max_pot_t.item())
        if feedback is not None:
            p = torch.cat((p, prev.to(p)), dim=1)
        return spikes_seq, p, {
            "min_potential": min_pot,
            "max_potential": max_pot,
            "within_16bit_potential": (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX),
            "max_abs_membrane": float(max(abs(min_pot), abs(max_pot))),
            "max_abs_tensor": max_abs_t,
        }

    @torch.no_grad()
    def _forward_exact_int(
        self,
        x_eff: torch.Tensor,
        state: torch.Tensor | None,
        w_eff: torch.Tensor,
        leak_eff: torch.Tensor,
        thr_eff: torch.Tensor,
        feedback: torch.Tensor | None,
        prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Точный int64-проход, побитово совпадающий с simulate_altai_network в NumPy и KNP."""
        bsz, t_len, _ = x_eff.shape
        if feedback is not None:
            feedback = feedback.double()
            prev = prev.double()
        x_i = torch.round(x_eff).to(torch.int64)
        w_i = torch.round(w_eff).to(torch.int64)
        leak_i = torch.round(leak_eff).to(torch.int64)
        thr_i = torch.round(thr_eff).to(torch.int64)

        # Binary spikes and 8-bit weights have exactly representable sums in float64.
        # Use BLAS for long CPU streams as well as CUDA.
        if x_i.is_cuda or (t_len >= 1024 and x_i.abs().max() <= 1 and w_i.abs().max() <= 255):
            drive_i = torch.round(torch.matmul(x_i.double(), w_i.double().T)).to(torch.int64)
        else:
            drive_i = torch.matmul(x_i, w_i.T)
        if self.do_not_save:
            p_pre = drive_i + self.potential_reset_value
            if self.leak_rev:
                sign = torch.where(p_pre < 0, -1, 1)
                p_leak = p_pre + leak_i.view(1, 1, -1) * sign
            else:
                p_leak = p_pre + leak_i.view(1, 1, -1)
            spikes_b = p_leak >= thr_i.view(1, 1, -1)
            min_pot = int(min(int(p_pre.min().item()), int(p_leak.min().item()), 0))
            max_pot = int(max(int(p_pre.max().item()), int(p_leak.max().item()), 0))

            p_end = p_leak[:, -1, :].clone()
            sp_end = spikes_b[:, -1, :]
            if self.is_diff and bool(torch.any(sp_end)):
                p_end[sp_end] -= thr_i.view(1, -1).expand_as(p_end)[sp_end]
            if self.is_reset:
                p_end = torch.where(sp_end, self.potential_reset_value, p_end)
            if self.saturate:
                neg_mask = (p_end <= -self.negative_activation_threshold) & (~(sp_end & self.is_reset))
                p_end = torch.where(neg_mask, -self.negative_activation_threshold, p_end)
            return spikes_b.to(x_eff.dtype), p_end.to(x_eff.dtype), {
                "min_potential": min_pot,
                "max_potential": max_pot,
                "within_16bit_potential": (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX),
                "max_abs_membrane": float(max(abs(min_pot), abs(max_pot))),
            }

        p = (
            torch.zeros((bsz, self.out_features), device=x_eff.device, dtype=torch.int64)
            if state is None
            else torch.round(state).to(device=x_eff.device, dtype=torch.int64)
        )
        leak_v = leak_i.view(1, -1)
        thr_v = thr_i.view(1, -1)
        out_sp = torch.zeros((bsz, t_len, self.out_features), device=x_eff.device, dtype=x_eff.dtype)
        min_pot = 0
        max_pot = 0
        for _ in range(self.pre_idle_ticks if state is None else 0):
            if feedback is not None:
                p = p + (prev @ feedback.T).long()
            p = p + (leak_v * torch.where(p < 0, -1, 1) if self.leak_rev else leak_v)
            min_pot = min(min_pot, int(p.min().item()))
            max_pot = max(max_pot, int(p.max().item()))
            sp_idle = p >= thr_v
            p = self._step_reset_int(p, sp_idle, thr_v)
            if feedback is not None:
                prev = sp_idle.double()

        for t in range(t_len):
            p = p + drive_i[:, t, :]
            if feedback is not None:
                p = p + (prev @ feedback.T).long()
            min_pot = min(min_pot, int(p.min().item()))
            max_pot = max(max_pot, int(p.max().item()))
            p = p + (leak_v * torch.where(p < 0, -1, 1) if self.leak_rev else leak_v)
            min_pot = min(min_pot, int(p.min().item()))
            max_pot = max(max_pot, int(p.max().item()))
            sp = p >= thr_v
            if feedback is not None:
                prev = sp.double()
            out_sp[:, t, :] = sp.to(x_eff.dtype)
            p = self._step_reset_int(p, sp, thr_v)
        if feedback is not None:
            p = torch.cat((p, prev.to(p)), dim=1)
        return out_sp, p.to(x_eff.dtype), {
            "min_potential": min_pot,
            "max_potential": max_pot,
            "within_16bit_potential": (min_pot >= ah.ALTAI_POTENTIAL_MIN) and (max_pot <= ah.ALTAI_POTENTIAL_MAX),
            "max_abs_membrane": float(max(abs(min_pot), abs(max_pot))),
        }


def altai_layers_from_spec(spec: ah.AltAINetworkSpec) -> dict[str, Any]:
    """Загружает AltAINetworkSpec (1 или 2 слоя AltAILIF) в модули AltAILIFLayer для проверки эквивалентности."""
    if len(spec.populations) == 1:
        pop = spec.populations[0]
        if any(pr.src_pop != "input" for pr in spec.projections):
            raise ValueError("Single-layer feedback is unsupported")
        w_mat = np.zeros((pop.n_neurons, spec.n_inputs), dtype=np.float32)
        mask = np.zeros((pop.n_neurons, spec.n_inputs), dtype=np.bool_)
        for pr in spec.projections:
            w_mat[pr.post, pr.pre] = pr.weight.astype(np.float32)
            mask[pr.post, pr.pre] = True
        pop_delay = spec.projections[0].delay if spec.projections else 1
        layer = AltAILIFLayer(
            in_features=spec.n_inputs,
            out_features=pop.n_neurons,
            threshold=torch.from_numpy(pop.activation_threshold.astype(np.float32)),
            leak_rev=pop.leak_rev,
            saturate=pop.saturate,
            do_not_save=pop.do_not_save,
            delay=pop_delay,
            connectivity_mask=torch.from_numpy(mask),
            quantize_weights=True,
            potential_reset_value=pop.potential_reset_value,
            negative_activation_threshold=pop.negative_activation_threshold,
            is_diff=pop.is_diff,
            is_reset=pop.is_reset,
            pre_idle_ticks=pop_delay if not pop.do_not_save else 0,
        )
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w_mat))
            layer.bias.copy_(torch.from_numpy(pop.potential_leak.astype(np.float32)))
        layer.eval()
        return {"kind": "single", "output": layer}

    if len(spec.populations) == 2:
        hidden_pop = [p for p in spec.populations if p.name != spec.output_pop][0]
        out_pop = spec.population(spec.output_pop)
        in_to_h_list = [pr for pr in spec.projections if pr.dst_pop == hidden_pop.name and pr.src_pop == "input"]
        in_to_out = [pr for pr in spec.projections if pr.dst_pop == out_pop.name and pr.src_pop == "input"]
        h_to_out_list = [pr for pr in spec.projections if pr.dst_pop == out_pop.name and pr.src_pop == hidden_pop.name]

        output_feedback = [pr for pr in spec.projections if pr.src_pop == out_pop.name and pr.dst_pop == out_pop.name]
        beta = None
        if output_feedback:
            ah.validate_output_adaptation(spec)
            beta = np.zeros(out_pop.n_neurons, dtype=np.int64)
            for pr in output_feedback:
                if pr.delay != 1 or np.any(pr.pre != pr.post) or np.any(pr.weight >= 0):
                    raise ValueError("Output feedback must be inhibitory diagonal with delay 1")
                np.add.at(beta, pr.post, -pr.weight.astype(np.int64))

        feedback = [pr for pr in spec.projections if pr.src_pop == hidden_pop.name and pr.dst_pop == hidden_pop.name]
        if any(pr.delay != 1 for pr in feedback):
            raise ValueError("Hidden feedback delay must be 1")
        hidden_inputs = spec.n_inputs + (hidden_pop.n_neurons if feedback else 0)
        w_h = np.zeros((hidden_pop.n_neurons, hidden_inputs), dtype=np.float32)
        m_h = np.zeros((hidden_pop.n_neurons, hidden_inputs), dtype=np.bool_)
        for pr in in_to_h_list:
            w_h[pr.post, pr.pre] = pr.weight.astype(np.float32)
            m_h[pr.post, pr.pre] = True

        for pr in feedback:
            w_h[pr.post, spec.n_inputs + pr.pre] = pr.weight.astype(np.float32)
            m_h[pr.post, spec.n_inputs + pr.pre] = True

        h_delay = in_to_h_list[0].delay if in_to_h_list else 1
        h_layer = AltAILIFLayer(
            in_features=hidden_inputs,
            recurrent=bool(feedback),
            out_features=hidden_pop.n_neurons,
            threshold=torch.from_numpy(hidden_pop.activation_threshold.astype(np.float32)),
            leak_rev=hidden_pop.leak_rev,
            saturate=hidden_pop.saturate,
            do_not_save=hidden_pop.do_not_save,
            delay=h_delay,
            connectivity_mask=torch.from_numpy(m_h),
            quantize_weights=True,
            potential_reset_value=hidden_pop.potential_reset_value,
            negative_activation_threshold=hidden_pop.negative_activation_threshold,
            is_diff=hidden_pop.is_diff,
            is_reset=hidden_pop.is_reset,
            pre_idle_ticks=h_delay if not hidden_pop.do_not_save else 0,
        )
        with torch.no_grad():
            h_layer.weight.copy_(torch.from_numpy(w_h))
            h_layer.bias.copy_(torch.from_numpy(hidden_pop.potential_leak.astype(np.float32)))
        h_layer.eval()

        total_out_in = spec.n_inputs + hidden_pop.n_neurons
        w_o = np.zeros((out_pop.n_neurons, total_out_in), dtype=np.float32)
        m_o = np.zeros((out_pop.n_neurons, total_out_in), dtype=np.bool_)
        for pr in in_to_out:
            w_o[pr.post, pr.pre] = pr.weight.astype(np.float32)
            m_o[pr.post, pr.pre] = True
        for pr in h_to_out_list:
            w_o[pr.post, spec.n_inputs + pr.pre] = pr.weight.astype(np.float32)
            m_o[pr.post, spec.n_inputs + pr.pre] = True

        o_layer = AltAILIFLayer(
            in_features=total_out_in,
            out_features=out_pop.n_neurons,
            threshold=torch.from_numpy(out_pop.activation_threshold.astype(np.float32)),
            leak_rev=out_pop.leak_rev,
            saturate=out_pop.saturate,
            do_not_save=out_pop.do_not_save,
            delay=h_to_out_list[0].delay if h_to_out_list else 1,
            connectivity_mask=torch.from_numpy(m_o),
            quantize_weights=True,
            potential_reset_value=out_pop.potential_reset_value,
            negative_activation_threshold=out_pop.negative_activation_threshold,
            is_diff=out_pop.is_diff,
            is_reset=out_pop.is_reset,
        )
        with torch.no_grad():
            o_layer.weight.copy_(torch.from_numpy(w_o))
            o_layer.bias.copy_(torch.from_numpy(out_pop.potential_leak.astype(np.float32)))
        o_layer.eval()
        bundle = {"kind": "two_layer", "hidden": h_layer, "output": o_layer}
        if beta is not None:
            bundle["output_feedback"] = torch.from_numpy(beta)
        return bundle

    raise ValueError(f"Неподдерживаемое число популяций в AltAINetworkSpec: {len(spec.populations)}")


@torch.no_grad()
def forward_altai_layers(
    layers_bundle: dict[str, Any],
    input_spikes: np.ndarray,
    *,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Выполняет инференс загруженной AltAI-модели на NumPy-массиве входных спайков (T, in).

    При задании chunk_size длинная непрерывная последовательность обрабатывается по частям
    с сохранением скрытого мембранного потенциала между соседними частями.
    """
    x = torch.from_numpy(np.asarray(input_spikes, dtype=np.float32)).unsqueeze(0)
    t_len = x.shape[1]
    if chunk_size is None or chunk_size >= t_len:
        chunks = [x]
    else:
        if chunk_size < 1:
            raise ValueError("chunk_size должен быть >= 1")
        chunks = list(x.split(int(chunk_size), dim=1))

    if layers_bundle["kind"] == "single":
        sp_parts = []
        min_pot = 0
        max_pot = 0
        within = True
        for chunk in chunks:
            sp, _, stats = layers_bundle["output"](chunk)
            sp_parts.append(sp.squeeze(0).cpu().numpy().astype(np.bool_))
            min_pot = min(min_pot, int(stats["min_potential"]))
            max_pot = max(max_pot, int(stats["max_potential"]))
            within = within and bool(stats["within_16bit_potential"])
        return np.concatenate(sp_parts, axis=0), {
            "min_potential": min_pot,
            "max_potential": max_pot,
            "within_16bit_potential": within,
        }

    sp_parts = []
    min_pot = 0
    max_pot = 0
    within = True
    h_state: torch.Tensor | None = None
    output_prev: torch.Tensor | None = None
    for chunk in chunks:
        h_sp, h_state, h_stats = layers_bundle["hidden"](chunk, state=h_state)
        o_in = torch.cat([chunk, h_sp], dim=-1)
        beta = layers_bundle.get("output_feedback")
        if beta is None:
            o_sp, _, o_stats = layers_bundle["output"](o_in)
        else:
            layer = layers_bundle["output"]
            w, leak, threshold = layer.effective_params()
            # Binary inputs and 8-bit weights sum exactly in float64.
            drive = (o_in.round().double() @ w.round().double().T).long()
            leak = torch.round(leak).to(torch.int64)
            threshold = torch.round(threshold).to(torch.int64)
            if output_prev is None:
                output_prev = torch.zeros((o_in.shape[0], layer.out_features), dtype=torch.int64)
            parts = []
            lo = hi = 0
            if not sp_parts:
                # The output also receives its leak on the two idle ticks.
                idle = leak + layer.potential_reset_value
                lo = min(0, layer.potential_reset_value, int(idle.min()))
                hi = max(0, layer.potential_reset_value, int(idle.max()))
            for t in range(o_in.shape[1]):
                p_pre = drive[:, t, :] + layer.potential_reset_value - output_prev * beta
                p_leak = p_pre + leak
                lo = min(lo, int(p_pre.min()), int(p_leak.min()))
                hi = max(hi, int(p_pre.max()), int(p_leak.max()))
                output_prev = (p_leak >= threshold).to(torch.int64)
                parts.append(output_prev)
            o_sp = torch.stack(parts, dim=1)
            o_stats = {"min_potential": lo, "max_potential": hi,
                       "within_16bit_potential": lo >= ah.ALTAI_POTENTIAL_MIN and hi <= ah.ALTAI_POTENTIAL_MAX}
        sp_parts.append(o_sp.squeeze(0).cpu().numpy().astype(np.bool_))
        min_pot = min(min_pot, int(h_stats["min_potential"]), int(o_stats["min_potential"]))
        max_pot = max(max_pot, int(h_stats["max_potential"]), int(o_stats["max_potential"]))
        within = within and bool(h_stats["within_16bit_potential"]) and bool(o_stats["within_16bit_potential"])
    return np.concatenate(sp_parts, axis=0), {
        "min_potential": min_pot,
        "max_potential": max_pot,
        "within_16bit_potential": within,
    }


def export_to_altai_spec(
    *,
    n_inputs: int,
    output_layer: AltAILIFLayer,
    hidden_layer: AltAILIFLayer | None = None,
    output_pop_name: str = "output",
    hidden_pop_name: str = "leaky",
) -> ah.AltAINetworkSpec:
    """Экспортирует 1- или 2-слойную сеть AltAILIFLayer в AltAINetworkSpec для KNP и Алтай-2."""
    with torch.no_grad():
        wo_q, lo_q, to_q = output_layer.effective_params(quantized=True)
        wo_np = torch.round(wo_q).cpu().numpy().astype(np.int32).T  # (in, out)
        lo_np = torch.round(lo_q).cpu().numpy().astype(np.int32)
        to_np = torch.round(to_q).cpu().numpy().astype(np.int32)

        out_pop = ah.AltAIPopulationSpec(
            name=output_pop_name,
            n_neurons=output_layer.out_features,
            activation_threshold=to_np,
            potential_leak=lo_np,
            potential_reset_value=output_layer.potential_reset_value,
            negative_activation_threshold=output_layer.negative_activation_threshold,
            is_diff=output_layer.is_diff,
            is_reset=output_layer.is_reset,
            leak_rev=output_layer.leak_rev,
            saturate=output_layer.saturate,
            do_not_save=output_layer.do_not_save,
        )

        if hidden_layer is None:
            pi, po = np.nonzero(wo_np)
            proj = ah.AltAIProjectionSpec(
                name="input_to_output",
                src_pop="input",
                dst_pop=output_pop_name,
                pre=pi.astype(np.int32),
                post=po.astype(np.int32),
                weight=wo_np[pi, po].astype(np.int32),
                delay=output_layer.delay,
            )
            return ah.AltAINetworkSpec(
                n_inputs=n_inputs,
                populations=[out_pop],
                projections=[proj],
                output_pop=output_pop_name,
                output_delay_ticks=output_layer.delay,
                ticks_per_sample=1,
            )

        wh_q, lh_q, th_q = hidden_layer.effective_params(quantized=True)
        wh_np = torch.round(wh_q).cpu().numpy().astype(np.int32).T  # (n_inputs, n_hidden)
        lh_np = torch.round(lh_q).cpu().numpy().astype(np.int32)
        th_np = torch.round(th_q).cpu().numpy().astype(np.int32)

        h_pop = ah.AltAIPopulationSpec(
            name=hidden_pop_name,
            n_neurons=hidden_layer.out_features,
            activation_threshold=th_np,
            potential_leak=lh_np,
            potential_reset_value=hidden_layer.potential_reset_value,
            negative_activation_threshold=hidden_layer.negative_activation_threshold,
            is_diff=hidden_layer.is_diff,
            is_reset=hidden_layer.is_reset,
            leak_rev=hidden_layer.leak_rev,
            saturate=hidden_layer.saturate,
            do_not_save=hidden_layer.do_not_save,
        )

        recurrent = hidden_layer.recurrent
        expected_inputs = n_inputs + (hidden_layer.out_features if recurrent else 0)
        if wh_np.shape[0] != expected_inputs:
            raise ValueError("Hidden weight dimensions do not match recurrent configuration")
        w_input_h = wh_np[:n_inputs]
        phi, pho = np.nonzero(w_input_h)
        proj_in_h = ah.AltAIProjectionSpec(
            name=f"input_to_{hidden_pop_name}",
            src_pop="input",
            dst_pop=hidden_pop_name,
            pre=phi.astype(np.int32),
            post=pho.astype(np.int32),
            weight=w_input_h[phi, pho].astype(np.int32),
            delay=hidden_layer.delay,
        )

        # Разделяем матрицу output на прямой skip от input (delay = h_delay + out_delay) и hidden -> output
        w_in_o = wo_np[:n_inputs]
        w_h_o = wo_np[n_inputs:]
        projections = [proj_in_h]
        if recurrent:
            w_feedback = wh_np[n_inputs:]
            pre, post = np.nonzero(w_feedback)
            projections.append(ah.AltAIProjectionSpec(
                name=f"{hidden_pop_name}_to_{hidden_pop_name}",
                src_pop=hidden_pop_name, dst_pop=hidden_pop_name,
                pre=pre.astype(np.int32), post=post.astype(np.int32),
                weight=w_feedback[pre, post].astype(np.int32), delay=1,
            ))

        pio, poo = np.nonzero(w_in_o)
        if pio.size:
            projections.append(
                ah.AltAIProjectionSpec(
                    name=f"input_to_{output_pop_name}",
                    src_pop="input",
                    dst_pop=output_pop_name,
                    pre=pio.astype(np.int32),
                    post=poo.astype(np.int32),
                    weight=w_in_o[pio, poo].astype(np.int32),
                    delay=hidden_layer.delay + output_layer.delay,
                )
            )
        pho2, poo2 = np.nonzero(w_h_o)
        if pho2.size:
            projections.append(
                ah.AltAIProjectionSpec(
                    name=f"{hidden_pop_name}_to_{output_pop_name}",
                    src_pop=hidden_pop_name,
                    dst_pop=output_pop_name,
                    pre=pho2.astype(np.int32),
                    post=poo2.astype(np.int32),
                    weight=w_h_o[pho2, poo2].astype(np.int32),
                    delay=output_layer.delay,
                )
            )

        return ah.AltAINetworkSpec(
            n_inputs=n_inputs,
            populations=[h_pop, out_pop],
            projections=projections,
            output_pop=output_pop_name,
            output_delay_ticks=hidden_layer.delay + output_layer.delay,
            ticks_per_sample=1,
        )
