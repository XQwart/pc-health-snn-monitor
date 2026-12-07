"""Один слой пороговых спайковых нейронов и перцептронное правило обучения.

Модель повторяет нейрон BLIFAT в KNP при potential_decay = 0: потенциал
каждую минуту начинается с нуля, нейрон спайкует, если сумма весов активных
входов (вместе с всегда активным входом смещения) не меньше порога.

Правило обучения локальное: изменение веса зависит только от входного спайка,
выходного спайка и спайка учителя (целевого выхода):

    должен был спайкнуть, но не спайкнул (с запасом margin) → w += lr·c⁺·x
    спайкнул (с запасом margin), хотя не должен был         → w −= lr·x

c⁺ — вес положительных примеров нейрона. По умолчанию 1: при c⁺ > 1 нейрон
спайкует уже при малой вероятности события, и ложные спайки резко
увеличивают MAE (проверено: при pos_balance = 0.5 78% спайков на val ложные).

Веса усредняются по всем обновлениям (усреднённый перцептрон): на
неразделимых данных последний шаг правила шумный, среднее — нет.
Само правило остаётся локальным, усреднение — обработка весов после шагов.

Маска связности задаёт, какие синапсы существуют; веса вне маски
остаются нулевыми, и в KNP такие синапсы не создаются.

Веса ограничены |w| ≤ WEIGHT_LIMIT и при экспорте округляются до кратных
WEIGHT_STEP. Тогда любая сумма весов точно представима и в float32, и
в double, и KNP даёт те же спайки, что numpy, независимо от порядка сложения.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

THRESHOLD = 1.0
WEIGHT_STEP = 2.0**-12
# Худший случай: ~330 активных входов × 8 < 2^12 — суммы кратных 2^-12
# остаются точными в 24-битной мантиссе float32.
WEIGHT_LIMIT = 8.0


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    lr: float = 0.01
    margin: float = 0.1
    batch_size: int = 32
    pos_balance: float = 0.0  # 0 — без балансировки, 1 — полная (neg/pos)
    max_pos_weight: float = 20.0
    patience: int = 2  # эпох без улучшения валидации до остановки
    shuffle: bool = True
    average: bool = True  # усреднённый перцептрон
    min_epoch: int = 0  # лучшая эпоха выбирается среди эпох ≥ min_epoch (0 — с исходных весов)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 0 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs ≥ 0, batch_size ≥ 1, patience ≥ 1")
        if not 0 <= self.min_epoch <= self.epochs:
            raise ValueError("min_epoch должен лежать в [0, epochs]")
        if self.lr <= 0 or self.margin < 0:
            raise ValueError("lr > 0, margin ≥ 0")
        if not 0 <= self.pos_balance <= 1 or self.max_pos_weight < 1:
            raise ValueError("pos_balance ∈ [0, 1], max_pos_weight ≥ 1")

    def to_dict(self) -> dict:
        return asdict(self)


def with_bias(spikes: np.ndarray) -> np.ndarray:
    """Добавляет вход смещения — нейрон, спайкующий каждую минуту (последний столбец)."""
    spikes = np.asarray(spikes)
    return np.hstack([spikes, np.ones((spikes.shape[0], 1), dtype=spikes.dtype)])


def init_weights(n_inputs: int, n_outputs: int) -> np.ndarray:
    """Нулевые веса (n_inputs + 1 смещение, n_outputs): сеть молчит, прогноз Δ = 0."""
    return np.zeros((n_inputs + 1, n_outputs), dtype=np.float32)


def quantize(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(weights, -WEIGHT_LIMIT, WEIGHT_LIMIT)
    return (np.round(clipped / WEIGHT_STEP) * WEIGHT_STEP).astype(np.float32)


def forward(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Выходные спайки (n, n_outputs) для входов с уже добавленным смещением."""
    return potentials(inputs, weights) >= THRESHOLD


def potentials(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if inputs.shape[1] != weights.shape[0]:
        raise ValueError("число входов (со смещением) и строк весов не совпадает")
    return np.asarray(inputs, dtype=np.float32) @ np.asarray(weights, dtype=np.float32)


def positive_weights(targets: np.ndarray, config: TrainConfig) -> np.ndarray:
    """c⁺ для каждого нейрона: (neg/pos)^pos_balance, не больше max_pos_weight."""
    pos = targets.sum(axis=0).astype(np.float64)
    neg = targets.shape[0] - pos
    ratio = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return np.clip(ratio**config.pos_balance, 1.0, config.max_pos_weight).astype(np.float32)


def train(
    inputs: np.ndarray,
    targets: np.ndarray,
    config: TrainConfig,
    score: Callable[[np.ndarray], float],
    weights: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, list[dict]]:
    """Обучает веса и возвращает лучшие по score (меньше — лучше) и историю эпох.

    inputs — спайки со смещением (n, n_in + 1), targets — целевые спайки
    (n, n_out), mask — существующие синапсы (по умолчанию все). score
    получает квантованные (при average — усреднённые) веса; эпоха 0 —
    исходные веса.
    """
    inputs = np.asarray(inputs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.bool_)
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("число входов и целей не совпадает")
    if weights is None:
        weights = init_weights(inputs.shape[1] - 1, targets.shape[1])
    weights = np.array(weights, dtype=np.float32)
    if mask is None:
        mask = np.ones(weights.shape, dtype=np.bool_)
    if mask.shape != weights.shape:
        raise ValueError("форма маски связности не совпадает с весами")
    weights *= mask
    allowed = mask.astype(np.float32)
    total, updates = np.zeros_like(weights), 0
    c_pos = positive_weights(targets, config)
    rng = np.random.default_rng(config.seed)

    best = quantize(weights)
    initial_score = score(best)
    best_score = initial_score if config.min_epoch == 0 else np.inf
    history = [{"epoch": 0, "under": None, "over": None, "val_score": initial_score, "seconds": 0.0}]
    log(f"epoch 0: val_score={initial_score:.4f}")
    stale = 0
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(len(inputs)) if config.shuffle else np.arange(len(inputs))
        under_total = over_total = 0
        for begin in range(0, len(order), config.batch_size):
            batch = order[begin : begin + config.batch_size]
            x, y = inputs[batch], targets[batch]
            u = x @ weights
            under = y & (u < THRESHOLD + config.margin)
            over = ~y & (u >= THRESHOLD - config.margin)
            under_total += int(under.sum())
            over_total += int(over.sum())
            error = under * c_pos - over.astype(np.float32)
            weights += config.lr * (x.T @ error) * allowed
            np.clip(weights, -WEIGHT_LIMIT, WEIGHT_LIMIT, out=weights)
            if config.average:
                total += weights
                updates += 1

        current = quantize(total / updates if config.average else weights)
        current_score = score(current)
        seconds = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "under": under_total,
                "over": over_total,
                "val_score": current_score,
                "seconds": round(seconds, 3),
            }
        )
        improved = epoch >= config.min_epoch and current_score < best_score
        log(
            f"epoch {epoch}: under={under_total} over={over_total} "
            f"val_score={current_score:.4f}{' *' if improved else ''} ({seconds:.1f}s)"
        )
        if improved:
            best, best_score, stale = current, current_score, 0
        elif epoch >= config.min_epoch:
            stale += 1
            if stale >= config.patience:
                log(f"ранняя остановка: {config.patience} эпох без улучшения")
                break
    return best, history
