"""Сквозной спайковый декодер без смещения и нормализованный MAE-лосс для HAT-обучения."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from output_code import DeltaOutputCode


class ZeroAnchorSpikeDecoder(nn.Module):
    """Линейная покомпонентная проекция выходных спайков в дельты строго без bias (0 при тишине)."""

    def __init__(
        self,
        n_metrics: int,
        neurons_per_metric: list[int],
        init_weights: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if len(neurons_per_metric) != n_metrics:
            raise ValueError("Длина neurons_per_metric должна совпадать с n_metrics")
        self.n_metrics = int(n_metrics)
        self.neurons_per_metric = [int(k) for k in neurons_per_metric]
        self.n_outputs = sum(self.neurons_per_metric)

        group_mat = torch.zeros(self.n_metrics, self.n_outputs, dtype=torch.float32)
        cursor = 0
        for m, k in enumerate(self.neurons_per_metric):
            group_mat[m, cursor : cursor + k] = 1.0
            cursor += k
        self.register_buffer("group_mask", group_mat)

        w_init = torch.zeros(self.n_outputs, dtype=torch.float32)
        if init_weights is not None:
            w_t = torch.as_tensor(init_weights, dtype=torch.float32)
            if w_t.shape != (self.n_outputs,):
                raise ValueError(f"Ожидались init_weights формы ({self.n_outputs},), получено {w_t.shape}")
            w_init.copy_(w_t)
        self.weight = nn.Parameter(w_init)

    @classmethod
    def from_output_code(cls, code: DeltaOutputCode) -> ZeroAnchorSpikeDecoder:
        """Создаёт декодер с начальными шагами, согласованными с DeltaOutputCode.values."""
        n_per_m = [2 * len(ts) for ts in code.thresholds]
        w0 = np.zeros(sum(n_per_m), dtype=np.float32)
        if code.values is not None:
            for j, ts in enumerate(code.thresholds):
                off = code._offsets[j]
                k_n = len(ts)
                vals = code.values[j]
                for k in range(k_n):
                    w0[off + k] = float(vals[k_n + k + 1] - (vals[k_n + k] if k > 0 else 0.0))
                    w0[off + k_n + k] = float(vals[k_n - k - 1] - (vals[k_n - k] if k > 0 else 0.0))
        else:
            for j, ts in enumerate(code.thresholds):
                off = code._offsets[j]
                k_n = len(ts)
                prev_up = 0.0
                for k, th in enumerate(ts):
                    w0[off + k] = float(th - prev_up)
                    w0[off + k_n + k] = float(-(th - prev_up))
                    prev_up = float(th)
        return cls(len(code.metrics), n_per_m, init_weights=w0)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """Декодирует спайки формы (..., n_outputs) в (..., n_metrics)."""
        eff = self.group_mask * self.weight.unsqueeze(0)
        return F.linear(spikes, eff, bias=None)

    def export_weights(self) -> np.ndarray:
        return self.weight.detach().cpu().numpy().astype(np.float64)


class NormalizedMAELoss(nn.Module):
    """Прямая дифференцируемая оптимизация среднего по метрикам MAE(pred, target) / MAE(0, target)."""

    def __init__(self, baseline_mae: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        base = torch.as_tensor(baseline_mae, dtype=torch.float32)
        self.eps = float(eps)
        self.register_buffer("baseline_mae", base.clone())
        # Метрики с нулевой базовой ошибкой исключаются аналогично forecast_metrics.mean_mae_ratio
        self.register_buffer("active_metrics", base > 1e-9)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        abs_err = torch.abs(pred - target)
        reduce_dims = tuple(range(abs_err.ndim - 1))
        if obs_mask is not None:
            m = obs_mask.to(abs_err.dtype)
            denom_pts = m.sum(dim=reduce_dims).clamp(min=1.0)
            mae_per_metric = (abs_err * m).sum(dim=reduce_dims) / denom_pts
            has_obs = m.sum(dim=reduce_dims) > 0
            valid = self.active_metrics & has_obs
        else:
            mae_per_metric = abs_err.mean(dim=reduce_dims)
            valid = self.active_metrics

        ratios = mae_per_metric / (self.baseline_mae + self.eps)
        if not bool(torch.any(valid)):
            return ratios.mean()
        return ratios[valid].mean()


def potential_range_loss(stats: dict, safe_limit: float = 28000.0) -> torch.Tensor:
    """Дифференцируемый штраф при приближении пика потенциала к int16 границе [-32768, 32767]."""
    max_abs = stats.get("max_abs_tensor")
    if isinstance(max_abs, torch.Tensor):
        over = F.relu(max_abs - float(safe_limit)) / 1000.0
        return over * over
    val = float(stats.get("max_abs_membrane", max(abs(stats.get("min_potential", 0.0)), abs(stats.get("max_potential", 0.0)))))
    over_f = max(0.0, val - float(safe_limit)) / 1000.0
    return torch.tensor(over_f * over_f, dtype=torch.float32)
