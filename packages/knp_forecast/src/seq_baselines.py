"""Последовательные ANN-бейзлайны (GRU, LSTM, Temporal Transformer) для прогноза дельт телеметрии.

Архитектуры работают на идентичных каузальных сдвиг-инвариантных окнах (B, M_in, 4, W)
с маской наблюдений, что и Host 1D-CNN, и напрямую оптимизируют NormalizedMAELoss.
Объединяют:
- каузальный междатчиковый контекст (cross-sensor projection на каждом шаге w = 0..W-1)
  с пометричным вентилем, защищающим редкие/постоянные датчики от ложного срабатывания;
- эмбеддинг целевого датчика и разделяемый по каналам временной энкодер (GRU / LSTM / Transformer);
- пометричную float32 MLP-голову (аналог PerMetricAnnHead) с масштабом out_scale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from output_code import DeltaOutputCode


class SequenceTelemetryNet(nn.Module):
    """Унифицированный временной энкодер (`gru`, `lstm`, `transformer`) поверх (B, M_in, 4, W)."""

    def __init__(
        self,
        n_metrics: int,
        target_indices: tuple[int, ...] | list[int] | None = None,
        arch: str = "gru",
        window: int = 16,
        d_model: int = 48,
        num_layers: int = 2,
        nhead: int = 4,
        d_ctx: int = 8,
        emb_dim: int = 16,
        head_hidden: int = 8,
        dropout: float = 0.10,
        out_scale: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if arch not in ("gru", "lstm", "transformer"):
            raise ValueError(f"Неизвестная архитектура {arch!r}; ожидалось gru | lstm | transformer")
        if arch == "transformer" and d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) должен делиться на nhead ({nhead})")

        self.n_metrics = int(n_metrics)
        tgt = list(range(self.n_metrics)) if target_indices is None else [int(i) for i in target_indices]
        if not tgt or any(i < 0 or i >= self.n_metrics for i in tgt):
            raise ValueError(f"Некорректные target_indices={tgt!r} при n_metrics={self.n_metrics}")
        self.target_indices = tuple(tgt)
        self.n_targets = len(self.target_indices)
        self.register_buffer("target_idx_t", torch.tensor(self.target_indices, dtype=torch.long))

        self.arch = arch
        self.host_arch = f"seq_{arch}"
        self.window = int(window)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.nhead = int(nhead)
        self.d_ctx = int(d_ctx)
        self.emb_dim = int(emb_dim)
        self.head_hidden = int(head_hidden)
        self.dropout = float(dropout)

        scale_t = (
            torch.ones(self.n_targets, dtype=torch.float32)
            if out_scale is None
            else torch.as_tensor(out_scale, dtype=torch.float32).clamp(min=1e-6)
        )
        if scale_t.shape != (self.n_targets,):
            raise ValueError(f"out_scale должен иметь форму ({self.n_targets},), получено {tuple(scale_t.shape)}")
        self.register_buffer("out_scale", scale_t)

        # Междатчиковый контекст на каждом шаге времени w = 0..W-1 с пометричным вентилем
        self.ctx_drop = nn.Dropout(max(dropout, 0.20))
        self.ctx_proj = nn.Linear(self.n_metrics * 4, self.d_ctx)
        self.ctx_norm = nn.LayerNorm(self.d_ctx)
        self.ctx_gate = nn.Parameter(torch.zeros(1, self.n_targets, 1, 1))

        # Эмбеддинг целевого датчика и входная проекция токена (B * M_out, W, d_model)
        self.m_emb = nn.Embedding(self.n_targets, self.emb_dim)
        self.register_buffer("target_ids", torch.arange(self.n_targets, dtype=torch.long))
        in_step_dim = 4 + self.d_ctx + self.emb_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_step_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )

        rnn_drop = dropout if num_layers > 1 else 0.0
        if arch == "gru":
            self.backbone: nn.Module = nn.GRU(
                self.d_model,
                self.d_model,
                num_layers=self.num_layers,
                batch_first=True,
                dropout=rnn_drop,
            )
            self.pos_emb = None
        elif arch == "lstm":
            self.backbone = nn.LSTM(
                self.d_model,
                self.d_model,
                num_layers=self.num_layers,
                batch_first=True,
                dropout=rnn_drop,
            )
            self.pos_emb = None
        else:
            self.pos_emb = nn.Parameter(torch.randn(1, self.window, self.d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=2 * self.d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.backbone = nn.TransformerEncoder(layer, num_layers=self.num_layers, enable_nested_tensor=False)

        self.out_norm = nn.LayerNorm(self.d_model)
        self.head_drop = nn.Dropout(dropout)

        # Пометричная float32 MLP-голова: каждый датчик независимо калибрует нелинейные признаки
        feat_dim = self.d_model * 2
        self.w1 = nn.Parameter(torch.empty(self.n_targets, self.head_hidden, feat_dim))
        self.b1 = nn.Parameter(torch.zeros(self.n_targets, self.head_hidden))
        self.w2 = nn.Parameter(torch.empty(self.n_targets, self.head_hidden))
        self.b2 = nn.Parameter(torch.zeros(self.n_targets))
        nn.init.kaiming_uniform_(self.w1, a=0.1)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)

    def active_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype).triu(1)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Извлекает представление (B, M_out, 2*d_model) для шага прогноза t."""
        if x.ndim != 4 or x.shape[1] != self.n_metrics or x.shape[2] != 4:
            raise ValueError(
                f"Ожидался тензор (B, {self.n_metrics}, 4, W), получено {tuple(x.shape)}"
            )
        bsz, _, _, w_len = x.shape

        # (B, W, M_in * 4) -> глобальный междатчиковый контекст (B, W, d_ctx) с вентилем по метрикам
        x_global = x.permute(0, 3, 1, 2).reshape(bsz, w_len, self.n_metrics * 4)
        ctx = F.gelu(self.ctx_norm(self.ctx_proj(self.ctx_drop(x_global))))
        ctx_exp = ctx.unsqueeze(1).expand(bsz, self.n_targets, w_len, self.d_ctx) * torch.sigmoid(self.ctx_gate)

        # Локальные каналы целевых метрик: (B, M_out, W, 4)
        x_loc = x[:, self.target_idx_t, :, :].permute(0, 1, 3, 2)
        emb = self.m_emb(self.target_ids).view(1, self.n_targets, 1, self.emb_dim).expand(
            bsz, self.n_targets, w_len, self.emb_dim
        )

        tok = self.in_proj(torch.cat([x_loc, ctx_exp, emb], dim=-1))  # (B, M_out, W, d_model)
        seq = tok.reshape(bsz * self.n_targets, w_len, self.d_model)

        if self.arch in ("gru", "lstm"):
            seq_out, _ = self.backbone(seq)
        else:
            assert self.pos_emb is not None
            pos = self.pos_emb[:, -w_len:, :] if w_len <= self.window else F.interpolate(
                self.pos_emb.transpose(1, 2), size=w_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            mask = self._causal_mask(w_len, seq.device, seq.dtype)
            seq_out = self.backbone(seq + pos, mask=mask)

        h_last = self.out_norm(seq_out[:, -1, :] + seq[:, -1, :])
        h_mean = seq_out.mean(dim=1)
        feat_pair = torch.cat([h_last, h_mean], dim=-1).view(bsz, self.n_targets, self.d_model * 2)
        return self.head_drop(feat_pair)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает непрерывный прогноз дельт (B, M_out) в физических единицах."""
        feat_pair = self.encode_sequence(x)  # (B, M_out, 2*d_model)
        h = F.gelu(torch.einsum("bmf,mhf->bmh", feat_pair, self.w1) + self.b1)
        return ((h * self.w2).sum(dim=-1) + self.b2) * self.out_scale.unsqueeze(0)

    @torch.no_grad()
    def predict_deltas(
        self,
        x: torch.Tensor,
        code: DeltaOutputCode | None = None,
        dec_weights: np.ndarray | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Батчевый инференс в совместимом с HybridAnnNet интерфейсе."""
        del code, dec_weights
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        preds: list[np.ndarray] = []
        for i0 in range(0, x.shape[0], batch_size):
            xb = x[i0 : i0 + batch_size].to(dev)
            preds.append(self.forward(xb).cpu().numpy().astype(np.float64))
        if was_training:
            self.train()
        return np.vstack(preds) if preds else np.zeros((0, self.n_targets), dtype=np.float64)


def polyak_update(
    avg: dict[str, torch.Tensor] | None,
    model: nn.Module,
    n_cnt: int,
) -> tuple[dict[str, torch.Tensor], int]:
    """Обновляет скользящее среднее Поляка по параметрам модели."""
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


def save_seq_bundle(
    run_dir: Path,
    model: SequenceTelemetryNet,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
) -> None:
    """Сохраняет последовательную модель в формате hybrid_host.pt."""
    cfg = {
        "host_arch": model.host_arch,
        "arch": model.arch,
        "n_metrics": model.n_metrics,
        "target_indices": list(model.target_indices),
        "window": model.window,
        "d_model": model.d_model,
        "num_layers": model.num_layers,
        "nhead": model.nhead,
        "d_ctx": model.d_ctx,
        "emb_dim": model.emb_dim,
        "head_hidden": model.head_hidden,
        "dropout": model.dropout,
    }
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "d_mad": np.asarray(d_mad, dtype=np.float32),
            "v_fill": np.asarray(v_fill, dtype=np.float32),
            "dec_weights": np.zeros(0, dtype=np.float64),
        },
        run_dir / "hybrid_host.pt",
    )
    (run_dir / "hybrid_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def load_seq_model_from_ckpt(ckpt: dict[str, Any]) -> SequenceTelemetryNet:
    """Восстанавливает SequenceTelemetryNet из загруженного чекпоинта."""
    cfg = ckpt["config"]
    model = SequenceTelemetryNet(
        n_metrics=int(cfg["n_metrics"]),
        target_indices=cfg.get("target_indices"),
        arch=str(cfg["arch"]),
        window=int(cfg["window"]),
        d_model=int(cfg["d_model"]),
        num_layers=int(cfg["num_layers"]),
        nhead=int(cfg["nhead"]),
        d_ctx=int(cfg["d_ctx"]),
        emb_dim=int(cfg["emb_dim"]),
        head_hidden=int(cfg.get("head_hidden", 8)),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def build_seq_model_for_dataset(
    arch: str,
    n_metrics: int,
    out_scale: np.ndarray | torch.Tensor,
    target_indices: tuple[int, ...] | list[int] | None = None,
    *,
    window: int = 16,
    d_model: int = 48,
    num_layers: int = 2,
    nhead: int = 4,
    d_ctx: int = 8,
    emb_dim: int = 16,
    head_hidden: int = 8,
    dropout: float = 0.10,
) -> SequenceTelemetryNet:
    """Конструктор последовательной модели с дефолтами под 20-03 и M100."""
    return SequenceTelemetryNet(
        n_metrics=n_metrics,
        target_indices=target_indices,
        arch=arch,
        window=window,
        d_model=d_model,
        num_layers=num_layers,
        nhead=nhead,
        d_ctx=d_ctx,
        emb_dim=emb_dim,
        head_hidden=head_hidden,
        dropout=dropout,
        out_scale=out_scale,
    )
