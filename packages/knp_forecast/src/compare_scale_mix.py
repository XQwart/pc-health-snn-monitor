"""Pair fixed and calibration-selected scales with the four reference heads."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_mix_skip import LABELS, MODELS, collect, metrics
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from scale_mix import ALPHAS, MIX, pick

NAMES = (*MODELS, "scaled")
GRID = [f"alpha_{a:.2f}" for a in ALPHAS]


def load(root, r, split, idx):
    d = collect(MIX, r, split)
    with np.load(root / r / f"{split}_predictions.npz") as z:
        for key in ["y", "timestamps"]:
            np.testing.assert_array_equal(z[key], d[key])
        np.testing.assert_array_equal(z["grid_predictions"][-1], d["skip"])
        np.testing.assert_array_equal(z["grid_predictions"][idx], z["scaled"])
        return (
            d
            | {"scaled": z["scaled"], "scaled_votes": z["votes"]}
            | dict(zip(GRID, z["grid_predictions"], strict=True))
        )


def measure(d):
    result = metrics(d)
    current = compare(d | {"skip": d["scaled"], "votes": d["scaled_votes"]})
    result["scaled"] = current["skip"]
    result["scaled_changes"] = {k: current[k] for k in result["random_changes"]}
    for key in GRID:
        result[key] = summary(d[key], d["y"])
    return result


def report(root):
    rows = {}
    blocks = []
    choices = {}
    lines = [
        "# Масштаб прямых связей в модели 16 + 16",
        "",
        "## Выбор α на cal",
        "",
        "Macro-F1 после повторного квантования и подбора порогов. Эпоха та же, что у исходной смешанной головы.",
        "",
        "| Запуск | Эпоха | 0 | 0,25 | 0,50 | 0,75 | 1 | Выбранная α |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in RUNS:
        model = json.loads((root / r / "model.json").read_text())
        scores = model["cal_macro"]
        idx = pick(scores)
        alpha = ALPHAS[idx]
        if model["selected_alpha"] != alpha or tuple(model["alphas"]) != ALPHAS:
            raise ValueError("unexpected calibration")
        choices[r] = alpha
        lines.append(
            f"| {r} | {model['epoch']} | "
            + " | ".join(f"{v:.6f}" for v in scores)
            + f" | {alpha:g} |"
        )
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = load(root, r, split, idx)
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            rows[f"{r} {split}"] = measure(d)
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("overlapping validation")
    val = measure(pooled)
    tests = [d for name, d in rows.items() if name.endswith("test")]
    means = {
        k: float(np.mean([d[k]["macro_f1"] for d in tests])) for k in (*NAMES, *GRID)
    }
    lines.extend(
        [
            "",
            "## Сравнение Macro-F1 по пяти классам",
            "",
            "| Отрезок | База | Случайные | Отбор | 16 + 16 | α по cal | Δ к 16 + 16 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    def row(name, s):
        lines.append(
            f"| {name} | "
            + " | ".join(f"{s[k]:.6f}" for k in NAMES)
            + f" | {s['scaled'] - s['skip']:+.6f} |"
        )

    for name, d in rows.items():
        row(name, {k: d[k]["macro_f1"] for k in NAMES})
    row("Общая val", {k: val[k]["macro_f1"] for k in NAMES})
    row("Средний test", means)
    ci = paired_interval(blocks, NAMES)
    lines.extend(
        [
            "",
            "## Скачки на общей валидации",
            "",
            "| Модель | Без голосов | Из них ≥6 °C | ≥3 °C найдено / ложные / пропуски | ≥6 °C найдено / ложные / пропуски |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, label in zip(NAMES, (*LABELS, "α по cal")):
        z = val[k]
        cells = [
            " / ".join(str(z[t][m]) for m in ("tp", "fp", "fn")) for t in ("3", "4")
        ]
        lines.append(
            f"| {label} | {z['silent']} | {z['silent_extreme']} | {cells[0]} | {cells[1]} |"
        )
    lines.extend(
        [
            "",
            "## Фиксированные значения для диагностики",
            "",
            "На каждом отрезке основную модель выбрали по cal до расчёта этой таблицы. Фиксированные варианты рассчитаны по квантованным весам.",
            "",
            "| α | Общая val | Средний test | Найдено ≥6 °C на val | Ложные ≥6 °C на val |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for a, k in zip(ALPHAS, GRID):
        lines.append(
            f"| {a:g} | {val[k]['macro_f1']:.6f} | {means[k]:.6f} | {val[k]['4']['tp']} | {val[k]['4']['fp']} |"
        )
    lines.extend(
        [
            "",
            "## Парный блочный бутстрэп",
            "",
            "95%-е интервалы разницы Macro-F1 между выбором по cal и каждой предыдущей моделью на общей val. Использованы 3 000 повторов по блокам из 60 окон внутри каждого отрезка при фиксированных моделях.",
            "",
        ]
    )
    for k, label in zip(MODELS, LABELS):
        lo, hi = ci[k]
        lines.append(f"- {label} — от {lo:+.6f} до {hi:+.6f}.")
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_mix_alpha.md)"])
    dump(
        root / "comparison.json",
        {
            "selected": choices,
            "by_run": rows,
            "pooled": val,
            "test_mean": means,
            "paired_ci": ci,
            "checked": sum(d["windows"] for d in rows.values()),
        },
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args().output)
