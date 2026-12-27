"""Compare the two-scale rule with its shared-scale control and archived models."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_stable_mix import NAMES, TITLES, load, measure
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump
from fixed_mix import DIRECT, project
from pair_mix import LEVELS, MIX, PAIRS, STABLE, choose

KEYS = (*NAMES, "pair")


def audit(root, r):
    m = json.loads((root / r / "model.json").read_text())
    idx = choose(m["blocks"])
    diag = choose(m["blocks"], True)
    if tuple(m["selected_alpha"]) != PAIRS[idx] or m["diagonal"] != PAIRS[diag][0]:
        raise ValueError("unexpected selection")
    with (
        np.load(MIX / r / "parameters.npz") as original,
        np.load(root / r / "grid.npz") as grid,
    ):
        np.testing.assert_array_equal(grid["alphas"], PAIRS)
        w = original["weights"]
        q = {a: project(w, a) for a in LEVELS}
        lookup = set()
        for (a, b), candidate in zip(PAIRS, grid["weights"], strict=True):
            if candidate[:DIRECT].tobytes() != w[:DIRECT].tobytes():
                raise ValueError("non-direct weights changed")
            np.testing.assert_array_equal(candidate[DIRECT:, :30], q[a][DIRECT:, :30])
            np.testing.assert_array_equal(candidate[DIRECT:, 30:], q[b][DIRECT:, 30:])
            lookup.add(candidate[DIRECT:].tobytes())
    return {
        "selected": PAIRS[idx],
        "shared": m["diagonal"],
        "unique": len(lookup),
        "scores": m["blocks"][idx],
        "shared_scores": m["blocks"][diag],
        "grid_scores": m["blocks"],
    }


def paired(root, r, split, choice):
    old = json.loads((STABLE / r / "model.json").read_text())
    d = load(STABLE, r, split, old)
    with np.load(root / r / f"{split}_predictions.npz") as z:
        for key in ("timestamps", "y"):
            np.testing.assert_array_equal(d[key], z[key])
        np.testing.assert_array_equal(
            z["grid_predictions"][PAIRS.index((choice["shared"],) * 2)], d["stable"]
        )
        np.testing.assert_array_equal(
            z["grid_predictions"][PAIRS.index(choice["selected"])], z["scaled"]
        )
        d.update(pair=z["scaled"], pair_votes=z["votes"])
    return d


def metrics(d):
    result = measure(d)
    current = compare(d | {"skip": d["pair"], "votes": d["pair_votes"]})
    result["pair"] = current["skip"]
    result["pair_changes"] = {k: current[k] for k in result["stable_changes"]}
    result["changed_vs_shared"] = int(np.count_nonzero(d["pair"] != d["stable"]))
    return result


def report(root):
    choices = {}
    rows = {}
    blocks = []
    lines = [
        "# Раздельный масштаб прямых связей Global WTA",
        "",
        "Каждая пара оценена с одним набором порогов на трёх последовательных блоках cal. Контроль использует одинаковый масштаб для всех классов.",
        "",
        "| Запуск | Общая α | α для 0–2 | α для 3–4 | Блок 1 | Блок 2 | Блок 3 | Минимум общей α | Матриц из 25 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in RUNS:
        c = audit(root, r)
        choices[r] = c
        a, b = c["selected"]
        lines.append(
            f"| {r} | {c['shared']:.2f} | {a:.2f} | {b:.2f} | "
            + " | ".join(f"{z:.5f}" for z in c["scores"])
            + f" | {min(c['shared_scores']):.5f} | {c['unique']} |"
        )
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = paired(root, r, split, c)
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            rows[f"{r} {split}"] = metrics(d)
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("overlapping validation")
    val = metrics(pooled)
    tests = [d for name, d in rows.items() if name.endswith("test")]
    means = {k: float(np.mean([d[k]["macro_f1"] for d in tests])) for k in KEYS}
    ci = paired_interval(blocks, KEYS)
    lines.extend(
        [
            "",
            "## Сравнение моделей",
            "",
            "Macro-F1 по пяти классам. Обнаружения и ложные тревоги приведены по общей валидации. Последняя колонка показывает 95%-й интервал разницы Macro-F1 на val между раздельным масштабом и соответствующей строкой. Парный бутстрэп использует 3 000 повторов по блокам из 60 окон внутри каждого отрезка.",
            "",
            "| Модель | Общая val | Средний test | ≥3 °C найдено / ложные | ≥6 °C найдено / ложные | Интервал разницы |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, label in zip(KEYS, (*TITLES, "Две α, три блока")):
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
            "| Отрезок | База | 16 + 16 | Шаг 0,25 | Общая α | Две α | Изменено ответов к общей α |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, z in rows.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{z[k]['macro_f1']:.6f}"
                for k in ("base", "skip", "fixed", "stable", "pair")
            )
            + f" | {z['changed_vs_shared']} |"
        )
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_mix_pair.md)"])
    dump(
        root / "comparison.json",
        {
            "pairs": PAIRS,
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
