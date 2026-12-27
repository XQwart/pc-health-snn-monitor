"""Paired, fold-stratified block bootstrap with shared draws across seeds."""

import json
import sys
from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds, targets
from evaluate_hybrid10 import summary
from forecast_data import load_split
from temporal_coverage import utc
from temporal_cv import FOLDS, MODELS, OUT, SEEDS


def collect(raw, root, models=MODELS):
    periods = {}
    data = []
    last = -1
    for fold in FOLDS:
        a, b = bounds(fold, raw.rows, 0)["val"]
        ts = raw.timestamps[a : b - 1]
        if last >= ts[0] or np.any(np.diff(raw.timestamps[a:b]) != 60000):
            raise ValueError("overlapping or discontinuous validation")
        last = raw.timestamps[b - 1]
        y = targets(raw.values[a:b], raw.metrics)
        pred = []
        for seed in SEEDS:
            with np.load(root / fold / f"seed{seed}" / "val.npz") as z:
                np.testing.assert_array_equal(ts, z["ts"])
                np.testing.assert_array_equal(y, z["y"])
                pred.append(np.stack([z[k] for k in models]))
        pred = np.stack(pred)
        if (
            pred.shape != (len(SEEDS), len(models), len(y))
            or not np.isin(pred, range(5)).all()
        ):
            raise ValueError("invalid predictions")
        periods[fold] = {
            "first_input": utc(ts[0]),
            "last_target": utc(last),
            "windows": len(y),
            "support": np.bincount(y, minlength=5).tolist(),
        }
        data.append((y, pred))
    return periods, data


def intervals(data, n=3000, reference=0):
    rng = np.random.default_rng(42)
    draws = np.zeros((n, len(SEEDS), data[0][1].shape[1], 25), dtype=np.int32)
    for y, pred in data:
        ids = 5 * y + pred
        blocks = np.stack(
            [
                np.apply_along_axis(np.bincount, -1, ids[..., i : i + 60], minlength=25)
                for i in range(0, len(y), 60)
            ]
        )
        counts = rng.multinomial(
            len(blocks), np.full(len(blocks), 1 / len(blocks)), size=n
        )
        draws += (counts @ blocks.reshape(len(blocks), -1)).reshape(draws.shape)
    cm = draws.reshape(*draws.shape[:-1], 5, 5)
    f1 = (
        (
            2
            * np.diagonal(cm, axis1=-2, axis2=-1)
            / np.maximum(1, cm.sum(-1) + cm.sum(-2))
        )
        .mean(-1)
        .mean(1)
    )
    return np.percentile(f1 - f1[:, [reference]], [2.5, 97.5], axis=0).T.tolist()


def compare(data, models=MODELS):
    ci = intervals(data)
    scores = {}
    truth = np.concatenate([y for y, _ in data])
    preds = np.concatenate([p for _, p in data], axis=-1)
    for i, name in enumerate(models):
        per_fold = np.array(
            [[summary(p[s, i], y)["macro_f1"] for s in SEEDS] for y, p in data]
        )
        pooled = [summary(preds[s, i], truth) for s in SEEDS]
        f1 = [p["macro_f1"] for p in pooled]
        scores[name] = {
            "primary": float(np.mean(f1)),
            "sd": float(np.std(f1)),
            "fold_mean": float(per_fold.mean()),
            "worst": float(per_fold.mean(1).min()),
            "fold_seed": per_fold.tolist(),
            "pooled": pooled,
            "delta_ci": ci[i],
        }
    return dict(
        sorted(
            scores.items(),
            key=lambda kv: (-kv[1]["primary"], -kv[1]["worst"], kv[1]["sd"]),
        )
    )


def report(periods, scores):
    rows = [
        "# Временная проверка Global WTA",
        "",
        "[Протокол и обозначения](../../docs/temporal_cv.md) · [Все метрики](comparison.json)",
        "",
        "| Фолд | Первый вход UTC | Последняя цель UTC | Окон | Классы 0–4 |",
        "|---|---|---|---:|---|",
    ]
    for f, p in periods.items():
        rows.append(
            f"| {f} | {p['first_input']} | {p['last_target']} | {p['windows']} | {p['support']} |"
        )
    rows += [
        "",
        "Macro-F1 по всем окнам каждого seed усреднён по трём seed. В столбцах фолдов показано среднее по seed. Интервал относится к парной разности с базой.",
        "",
        "| Вариант | Macro-F1 ± σ | Δ | 95% интервал Δ | f40 | f50 | f60 | Среднее фолдов |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    detail = [
        "",
        "## Macro-F1 по seed 0, 1, 2",
        "",
        "| Вариант | f40 | f50 | f60 | Все окна |",
        "|---|---|---|---|---|",
    ]
    jumps = [
        "",
        "## Скачки за минуту",
        "",
        "Средние количества TP / FP / FN на один seed. Дробные значения возникают при усреднении.",
        "",
        "| Вариант | ≥3 °C | ≥6 °C |",
        "|---|---|---|",
    ]

    def fmt(values):
        return " / ".join(f"{v:.4f}" for v in values)

    for k, s in scores.items():
        lo, hi = s["delta_ci"]
        folds = np.mean(s["fold_seed"], axis=1)
        rows.append(
            f"| {k} | {s['primary']:.4f} ± {s['sd']:.4f} | {s['primary'] - scores['base']['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
            + " | ".join(f"{v:.4f}" for v in folds)
            + f" | {s['fold_mean']:.4f} |"
        )
        detail.append(
            f"| {k} | "
            + " | ".join(map(fmt, s["fold_seed"]))
            + " | "
            + fmt([p["macro_f1"] for p in s["pooled"]])
            + " |"
        )
        jumps.append(
            f"| {k} | "
            + " | ".join(
                " / ".join(
                    f"{np.mean([p[c][key] for p in s['pooled']]):.1f}"
                    for key in ("tp", "fp", "fn")
                )
                for c in ("3", "4")
            )
            + " |"
        )
    return "\n".join(rows + detail + jumps) + "\n"


if __name__ == "__main__":
    periods, data = collect(load_split(Path(sys.argv[1]), "train"), OUT)
    scores = compare(data)
    (OUT / "comparison.json").write_text(
        json.dumps({"periods": periods, "scores": scores}, indent=2)
    )
    (OUT / "report.md").write_text(report(periods, scores))
