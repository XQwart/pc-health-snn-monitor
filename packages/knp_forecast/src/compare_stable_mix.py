"""Audit fine-grid calibration and pair predictions on identical windows."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_mix_skip import LABELS, MODELS, collect, metrics
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from fixed_mix import DIRECT, project
from scale_mix import FINE, MIX, stable_pick

PREV = {
    "joint": Path("runs/encoder_mix_alpha"),
    "fixed": Path("runs/encoder_mix_fixed"),
}
NAMES = (*MODELS, *PREV, "pooled_cal", "stable")
TITLES = (
    *LABELS,
    "Пересчёт центров",
    "Фиксированные, шаг 0,25",
    "Шаг 0,05, весь cal",
    "Шаг 0,05, три блока",
)
GRID = [f"alpha_{a:.2f}" for a in FINE]


def audit(out, r):
    m = json.loads((out / "model.json").read_text())
    idx = stable_pick(m["blocks"])
    best = max(range(len(FINE)), key=lambda i: (m["cal_macro"][i], FINE[i]))
    if (
        not m["fixed_centers"]
        or tuple(m["alphas"]) != FINE
        or FINE[idx] != m["selected_alpha"]
        or FINE[best] != m["pooled_alpha"]
    ):
        raise ValueError("invalid calibration")
    with (
        np.load(MIX / r / "parameters.npz") as original,
        np.load(out / "grid.npz") as z,
    ):
        old = original["weights"]
        np.testing.assert_array_equal(z["alphas"], FINE)
        codes = []
        for a, w in zip(FINE, z["weights"], strict=True):
            np.testing.assert_array_equal(w, project(old, a))
            if w[:DIRECT].tobytes() != old[:DIRECT].tobytes():
                raise ValueError("non-direct weights changed")
            codes.append(w[DIRECT:].tobytes())
        m["unique_masks"] = len(set(codes))
        m["same_as_one"] = [a for a, c in zip(FINE, codes) if c == codes[-1]]
    return m


def load(root, r, split, m):
    d = collect(MIX, r, split)
    name = f"{split}_predictions.npz"
    for k, folder in {**PREV, "stable": root}.items():
        with np.load(folder / r / name) as z:
            for field in ("y", "timestamps"):
                np.testing.assert_array_equal(z[field], d[field])
            np.testing.assert_array_equal(z["grid_predictions"][-1], d["skip"])
            d[k] = z["scaled"]
            d[k + "_votes"] = z["votes"]
            if k == "stable":
                pred = z["grid_predictions"]
                np.testing.assert_array_equal(
                    pred[FINE.index(m["selected_alpha"])], d[k]
                )
                d["pooled_cal"] = pred[FINE.index(m["pooled_alpha"])]
                d.update(zip(GRID, pred, strict=True))
    return d


def measure(d):
    result = metrics(d)
    for k in (*PREV, "stable"):
        z = compare(d | {"skip": d[k], "votes": d[k + "_votes"]})
        result[k] = z["skip"]
        result[k + "_changes"] = {key: z[key] for key in result["random_changes"]}
    for k in ("pooled_cal", *GRID):
        result[k] = summary(d[k], d["y"])
    return result


def report(root):
    rows = {}
    blocks = []
    choices = {}
    lines = [
        "# Подбор α по худшему временному блоку cal",
        "",
        "| Запуск | α по блокам | Блок 1 | Блок 2 | Блок 3 | α по всему cal | Разных матриц весов |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in RUNS:
        m = audit(root / r, r)
        choices[r] = {
            k: m[k]
            for k in (
                "selected_alpha",
                "pooled_alpha",
                "unique_masks",
                "same_as_one",
                "blocks",
                "support",
                "cal_macro",
            )
        }
        a = m["selected_alpha"]
        lines.append(
            f"| {r} | {a:.2f} | "
            + " | ".join(f"{z:.5f}" for z in m["blocks"][FINE.index(a)])
            + f" | {m['pooled_alpha']:.2f} | {m['unique_masks']} |"
        )
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = load(root, r, split, m)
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
    ci = paired_interval(blocks, NAMES)
    lines.extend(
        [
            "",
            "## Сравнение моделей",
            "",
            "Macro-F1 по пяти классам. Обнаружения и ложные тревоги приведены по общей валидации. Последняя колонка показывает 95%-й интервал разницы Macro-F1 на val между выбором по блокам и соответствующей строкой. Парный бутстрэп использует 3 000 повторов по блокам из 60 окон внутри каждого отрезка.",
            "",
            "| Модель | Общая val | Средний test | ≥3 °C найдено / ложные | ≥6 °C найдено / ложные | Интервал разницы |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, label in zip(NAMES, TITLES):
        z = val[k]
        interval = f"{ci[k][0]:+.5f} … {ci[k][1]:+.5f}" if k in ci else "—"
        lines.append(
            f"| {label} | {z['macro_f1']:.6f} | {means[k]:.6f} | {z['3']['tp']} / {z['3']['fp']} | {z['4']['tp']} / {z['4']['fp']} | {interval} |"
        )
    lines.extend(
        [
            "",
            "## Результаты по отрезкам",
            "",
            "| Отрезок | База | 16 + 16 | Шаг 0,25 | Шаг 0,05, весь cal | Шаг 0,05, три блока |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, z in rows.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{z[k]['macro_f1']:.6f}"
                for k in ("base", "skip", "fixed", "pooled_cal", "stable")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Фиксированные α для диагностики",
            "",
            "| α | Общая val | Средний test | ≥6 °C на val найдено / ложные |",
            "|---:|---:|---:|---:|",
        ]
    )
    for a, k in zip(FINE, GRID):
        z = val[k]
        lines.append(
            f"| {a:.2f} | {z['macro_f1']:.6f} | {means[k]:.6f} | {z['4']['tp']} / {z['4']['fp']} |"
        )
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_mix_stable.md)"])
    dump(
        root / "comparison.json",
        {
            "alphas": FINE,
            "selection": choices,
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
