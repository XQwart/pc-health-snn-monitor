# QAT в AltAI — переход между стадиями и код квантователя

Фрагменты из текущих исходников проекта. Внутри блоков сохранён исходный код, внешний отступ снят для чтения.

Полные файлы доступны в проекте

- [torch_altai.py](../packages/knp_forecast/src/torch_altai.py)
- [train_torch_altai.py](../packages/knp_forecast/src/train_torch_altai.py)
- [altai_hardware.py](../packages/knp_forecast/src/altai_hardware.py)
- [hybrid_model.py](../packages/knp_forecast/src/hybrid_model.py)

## Переход гибридов на QAT

Общий цикл для `hybrid_altai_v2` и `hybrid_altai_v2_2tick`. На границе стадий тренер восстанавливает лучшие веса первой стадии, калибрует спайковые слои, включает QAT, проверяет калиброванную сеть на валидации, размораживает декодер и пересоздаёт оптимизатор. Слой `hidden_snn` есть в двухслойном гибриде.

Источник — `train_torch_altai.py`, строки 1105–1136.

```python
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
```

## Переход чистой модели на QAT

У чистой модели отдельные группы AdamW для слоя памяти, выходного слоя и декодера. `qat_lr_scale` масштабирует их начальные скорости обучения.

Источник — `train_torch_altai.py`, строки 773–810.

```python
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
```

## Включение квантования в гибриде

Оба спайковых слоя, если оба есть, переходят на квантованные параметры. `surrogate_k_qat` задаёт коэффициент суррогатного градиента AltAILIF.

Источник — `train_torch_altai.py`, строки 494–501.

```python
def set_quantized(self, flag: bool, surrogate_k_qat: float = 0.16) -> None:
    if self.hidden_snn is not None:
        self.hidden_snn.quantize_weights = flag
    self.output_snn.quantize_weights = flag
    if flag:
        if self.hidden_snn is not None:
            self.hidden_snn.surrogate_k = surrogate_k_qat
        self.output_snn.surrogate_k = surrogate_k_qat
```

## Где слой AltAILIF вызывает квантователи

В прямом проходе QAT слой использует значения из `effective_params`: квантованные веса, утечку и порог.

Источник — `torch_altai.py`, строки 256–267.

```python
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
```

## Калибровка масштаба перед QAT

Для выхода без памяти калибровка переносит эффективное смещение в утечку, оставляя порог активации равным 1. Для накопительного слоя масштабирует и порог, и утечку.

Источник — `torch_altai.py`, строки 269–306.

```python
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
```

## Полная реализация квантователя весов и STE

Тренер импортирует PyTorch-квантователь из `torch_altai.py`. Проекция выполняется по строкам матрицы весов. На нейрон приходится до четырёх ненулевых целых модулей веса. Знак восстанавливается после проекции, а маска запрещённых связей применяется в прямом и обратном проходах.

Источник — `torch_altai.py`, строки 26–122.

```python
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
```

## Квантование утечки и порога, суррогатный градиент

Утечка округляется и ограничивается диапазоном от −16 384 до 16 383. Порог округляется до целого в диапазоне от 1 до 65 535. `SurrogateSpike` возвращает бинарный спайк и использует сглаженную производную при обратном проходе.

Источник — `torch_altai.py`, строки 125–173.

```python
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
```

## Аппаратные константы

`torch_altai.py` использует эти константы из модуля `altai_hardware`. Реализация QAT-квантователя дана выше целиком.

Источник — `altai_hardware.py`, строки 30–35.

```python
ALTAI_MAX_WEIGHT_MAG = 255
ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON = 4
ALTAI_POTENTIAL_MIN = -32768
ALTAI_POTENTIAL_MAX = 32767
ALTAI_BIAS_MIN = -16384
ALTAI_BIAS_MAX = 16383
```

## Термометр CNN с alpha1

При `alpha1 = 1.2` и трёх линиях пороги равны 0.2, 0.6 и 1.0. Это кодирование признаков CNN перед спайковым слоем. Во время обучения прямой проход даёт бинарные спайки, а обратный использует линейное приближение около порогов.

Источник — `hybrid_model.py`, строки 404–426.

```python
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
```
