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
    if "joint" in d:
        result["joint"] = compare(d | {"skip": d["joint"], "votes": d["joint_votes"]})[
            "skip"
        ]
    for key in GRID:
        result[key] = summary(d[key], d["y"])
    return result


def audit_fixed(root, r):
    from fixed_mix import DIRECT, project

    with (
        np.load(MIX / r / "parameters.npz") as old,
        np.load(root / r / "grid.npz") as grid,
    ):
        original = old["weights"]
        np.testing.assert_array_equal(grid["alphas"], ALPHAS)
        rows = []
        for a, w in zip(ALPHAS, grid["weights"], strict=True):
            np.testing.assert_array_equal(w, project(original, a))
            if (
                w.dtype != original.dtype
                or w[:DIRECT].tobytes() != original[:DIRECT].tobytes()
            ):
                raise ValueError("non-direct weights changed")
            rows.append(
                {
                    "alpha": a,
                    "active": int(np.count_nonzero(w[DIRECT:])),
                    "ratio": float(
                        np.abs(w[DIRECT:]).sum() / np.abs(original[DIRECT:]).sum()
                    ),
                }
            )
        return rows


def report(root):
    fixed = json.loads((root / RUNS[0] / "model.json").read_text()).get(
        "fixed_centers", False
    )
    names = (*MODELS, "joint", "scaled") if fixed else NAMES
    labels = (
        (*LABELS, "Общие центры с пересчётом", "Фиксированные центры")
        if fixed
        else (*LABELS, "α по cal")
    )
    stats = {}

    rows = {}
    blocks = []
    choices = {}
    lines = [
        "# Фиксированные центры для прямых связей 16 + 16"
        if fixed
        else "# Масштаб прямых связей в модели 16 + 16",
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
        if model.get("fixed_centers", False) != fixed:
            raise ValueError("mixed protocols")
        if fixed:
            stats[r] = audit_fixed(root, r)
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
            if fixed:
                with np.load(
                    Path("runs/encoder_mix_alpha") / r / f"{split}_predictions.npz"
                ) as old:
                    for k in ("timestamps", "y"):
                        np.testing.assert_array_equal(old[k], d[k])
                    d["joint"] = old["scaled"]
                    d["joint_votes"] = old["votes"]
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            rows[f"{r} {split}"] = measure(d)
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("overlapping validation")
    val = measure(pooled)
    tests = [d for name, d in rows.items() if name.endswith("test")]
    means = {
        k: float(np.mean([d[k]["macro_f1"] for d in tests])) for k in (*names, *GRID)
    }
    lines.extend(
        [
            "",
            "## Сравнение Macro-F1 по пяти классам",
            "",
            "| Отрезок | " + " | ".join(labels) + " | Δ к 16 + 16 |",
            "|---|" + "---:|" * (len(names) + 1),
        ]
    )

    def row(name, s):
        lines.append(
            f"| {name} | "
            + " | ".join(f"{s[k]:.6f}" for k in names)
            + f" | {s['scaled'] - s['skip']:+.6f} |"
        )

    for name, d in rows.items():
        row(name, {k: d[k]["macro_f1"] for k in names})
    row("Общая val", {k: val[k]["macro_f1"] for k in names})
    row("Средний test", means)
    ci = paired_interval(blocks, names)
    lines.extend(
        [
            "",
            "## Скачки на общей валидации",
            "",
            "| Модель | Без голосов | Из них ≥6 °C | ≥3 °C найдено / ложные / пропуски | ≥6 °C найдено / ложные / пропуски |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, label in zip(names, labels):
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
    for k, label in zip(names[:-1], labels[:-1]):
        lo, hi = ci[k]
        lines.append(f"- {label} — от {lo:+.6f} до {hi:+.6f}.")
    if fixed:
        lines.extend(
            [
                "",
                "## Прямые веса после округления",
                "",
                "В ячейках указаны число ненулевых прямых весов из 1 600 и доля исходной суммы их модулей. Все остальные веса совпали побитно.",
                "",
                "| Запуск | 0 | 0,25 | 0,5 | 0,75 | 1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r, entries in stats.items():
            lines.append(
                f"| {r} | "
                + " | ".join(f"{e['active']} / {e['ratio']:.1%}" for e in entries)
                + " |"
            )
    doc = "encoder_mix_fixed" if fixed else "encoder_mix_alpha"
    lines.extend(["", f"[Протокол и выводы](../../docs/{doc}.md)"])
    dump(
        root / "comparison.json",
        {
            **({"direct_weights": stats} if fixed else {}),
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
