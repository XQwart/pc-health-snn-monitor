"""Обучение спайковой сети прогноза дельт (вариант A: веса учатся в Python).

Только train: fit-часть — подбор энкодера, выходного кода, значений декодера
и весов; val-часть (последние минуты train) — ранняя остановка. Test не читается.
Результат — папка запуска для evaluate_forecaster.py.

С --epochs 0 сохраняются нулевые веса: сеть молчит и повторяет прогноз Δ = 0.
Это проверка подготовки данных без обучения.

Связность (--connectivity) — какие входы подключены к выходным нейронам метрики:
  own+deltas  уровень и дельта своей метрики + дельты всех метрик (по умолчанию)
  own         только уровень и дельта своей метрики
  deltas      только дельты всех метрик
  full        все входы
Смещение подключено всегда. Полная связность переобучается: уровни всех
метрик описывают конкретные режимы работы fit-периода, которые на val не
повторяются.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import forecast_metrics as fm
from legacy import perceptron
from forecast_data import encode_split, fit_val_rows, load_split, make_pairs, rows_as_segment
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder


CONNECTIVITY = ("own+deltas", "own", "deltas", "full")


def connectivity_mask(encoder, code: DeltaOutputCode, mode: str) -> np.ndarray:
    """Разрешённые синапсы (n_inputs + 1, n_outputs); последняя строка — смещение."""
    if mode not in CONNECTIVITY:
        raise ValueError(f"неизвестная связность {mode!r}")
    input_metric, is_delta = [], []
    for j, c in enumerate(encoder.codes):
        input_metric += [j] * c.size
        is_delta += [False] * len(c.centers) + [True] * (2 * len(c.delta_thresholds))
    input_metric, is_delta = np.array(input_metric), np.array(is_delta)
    own = input_metric[:, None] == code.metric_of_output()[None, :]
    deltas = np.broadcast_to(is_delta[:, None], own.shape)
    allowed = {
        "own+deltas": own | deltas,
        "own": own,
        "deltas": deltas,
        "full": np.ones_like(own),
    }[mode]
    return np.vstack([allowed, np.ones((1, code.n_outputs), dtype=np.bool_)])


def prepare(data_dir: Path, val_fraction: float, n_level_neurons: int):
    train = load_split(data_dir, "train")
    fit_rows, val_rows = fit_val_rows(train, val_fraction)
    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=n_level_neurons
    )
    spikes = encode_split(encoder, train)
    fit, val = make_pairs(train, spikes, fit_rows), make_pairs(train, spikes, val_rows)
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit.deltas)
    return train, (fit_rows, val_rows), encoder, code, fit, val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--output", type=Path, required=True, help="новая папка запуска")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-level-neurons", type=int, default=16)
    parser.add_argument("--connectivity", choices=CONNECTIVITY, default=CONNECTIVITY[0])
    defaults = perceptron.TrainConfig()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--margin", type=float, default=defaults.margin)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--pos-balance", type=float, default=defaults.pos_balance)
    parser.add_argument("--max-pos-weight", type=float, default=defaults.max_pos_weight)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument(
        "--min-epoch", type=int, default=defaults.min_epoch,
        help="выбирать лучшую эпоху не раньше этой (1 — сохранить обученные веса, даже если нулевые лучше)",
    )
    parser.add_argument("--no-shuffle", action="store_true", help="минуты по порядку времени")
    parser.add_argument("--no-average", action="store_true", help="веса последнего шага без усреднения")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()

    config = perceptron.TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        margin=args.margin,
        batch_size=args.batch_size,
        pos_balance=args.pos_balance,
        max_pos_weight=args.max_pos_weight,
        patience=args.patience,
        min_epoch=args.min_epoch,
        shuffle=not args.no_shuffle,
        average=not args.no_average,
        seed=args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    train, (fit_rows, val_rows), encoder, code, fit, val = prepare(
        args.data, args.val_fraction, args.n_level_neurons
    )
    x_fit, x_val = perceptron.with_bias(fit.spikes), perceptron.with_bias(val.spikes)
    y_fit = code.targets(fit.deltas)
    mask = connectivity_mask(encoder, code, args.connectivity)
    print(
        f"входов {encoder.n_inputs} (+1 смещение), выходов {code.n_outputs}, "
        f"связность {args.connectivity}: синапсов до {int(mask.sum())}"
    )
    print(f"пар fit {len(fit)}, val {len(val)}; спайков на минуту {fit.spikes.sum(1).mean():.1f}")
    print(f"доля целевых спайков: {y_fit.mean():.4f}")

    def val_score(weights: np.ndarray) -> float:
        predicted = code.decode(perceptron.forward(x_val, weights))
        return fm.mean_mae_ratio(val.deltas, predicted)

    weights, history = perceptron.train(x_fit, y_fit, config, val_score, mask=mask)

    val_pred = code.decode(perceptron.forward(x_val, weights))
    rows = fm.error_rows(train.metrics, val.deltas, val_pred)
    spikes_rows = fm.spike_rows(code.labels(), code.targets(val.deltas), perceptron.forward(x_val, weights))

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    np.savez_compressed(
        args.output / "weights.npz",
        weights=weights,
        threshold=np.float32(perceptron.THRESHOLD),
        weight_step=np.float64(perceptron.WEIGHT_STEP),
    )
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows)
    fm.write_csv(args.output / "val_spikes_numpy.csv", spikes_rows)
    run = {
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {
            "fit": [fit_rows.start, fit_rows.stop],
            "val": [val_rows.start, val_rows.stop],
        },
        "pairs": {"fit": len(fit), "val": len(val)},
        "val_fraction": args.val_fraction,
        "n_level_neurons": args.n_level_neurons,
        "n_inputs": encoder.n_inputs,
        "n_outputs": code.n_outputs,
        "connectivity": args.connectivity,
        "allowed_synapses": int(mask.sum()),
        "nonzero_synapses": int(np.count_nonzero(weights)),
        "train_config": config.to_dict(),
        "best_epoch": min(
            (h for h in history if h["epoch"] >= config.min_epoch), key=lambda h: h["val_score"]
        )["epoch"],
        "val_numpy": fm.summary(rows),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"сохранено в {args.output}")


if __name__ == "__main__":
    main()
