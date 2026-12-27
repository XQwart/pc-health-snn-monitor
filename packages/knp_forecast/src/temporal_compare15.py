"""Paired comparisons and conditional Strong decisions for the fifteen candidates."""

import json
import sys

import numpy as np
from forecast_data import load_split
from temporal_report import collect, compare, intervals, report
from temporal_strong import ALL, GRID, MODELS, OUTPUT, ROOT


def analyze(raw):
    periods, data = collect(raw, OUTPUT, ALL)
    scores = compare(data, ALL)
    previous = json.loads((ROOT / "comparison.json").read_text())
    for name, ci in zip(
        ALL, intervals(data, reference=ALL.index("fixed")), strict=True
    ):
        scores[name]["fixed_ci"] = ci
    for name, ci in zip(
        ALL, intervals(data, reference=ALL.index("combined")), strict=True
    ):
        scores[name]["combined_minus_model_ci"] = [-ci[1], -ci[0]]
    if periods != previous["periods"] or any(
        scores[k] != previous["scores"][k] for k in MODELS
    ):
        raise ValueError("the previous fourteen scores changed")
    for name, ci in zip(
        ALL, intervals(data, reference=ALL.index("strong")), strict=True
    ):
        scores[name]["strong_minus_model_ci"] = [-ci[1], -ci[0]]
    return periods, scores


def diagnostic(z):
    old, new = z["old_bit"], z["new_bit"]
    changed = z["strong"] != z["combined"]
    if np.any(changed & (old == new)):
        raise ValueError("class changed without Strong")
    pos = z["y"] >= 3
    neg = (z["y"] >= 1) & ~pos
    return {
        "bits": int((old != new).sum()),
        "classes": int(changed.sum()),
        "tp": [int((pos & v).sum()) for v in (old, new)],
        "fp": [int((neg & v).sum()) for v in (old, new)],
    }


def render(periods, scores, diag):
    text = (
        report(periods, scores)
        .replace("Временная проверка Global WTA", "Сбалансированное обучение Strong")
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv15.md")
    )
    rows = [
        "",
        "## Сравнение с предыдущими моделями",
        "",
        "Δ = Macro-F1 strong минус Macro-F1 указанной модели. Интервалы парные, без поправки на множественные сравнения.",
        "",
        "| Вариант | Δ | 95% интервал | Побед strong из 9 |",
        "|---|---:|---:|---:|",
    ]
    new = scores["strong"]
    for k, s in scores.items():
        if k == "strong":
            continue
        lo, hi = s["strong_minus_model_ci"]
        wins = int(np.sum(np.array(new["fold_seed"]) > np.array(s["fold_seed"])))
        rows.append(
            f"| {k} | {new['primary'] - s['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {wins} |"
        )
    rows += [
        "",
        "## Решения Strong и итоговые классы",
        "",
        "TP и FP относятся к бинарному решению Strong только на окнах с истинными классами 1–4. В двух последних столбцах учитываются все окна val.",
        "",
        "| Запуск | Эпоха | Fit до балансировки 1–2 / 3–4 | TP до → после | FP до → после | Изменено решений Strong | Изменено классов |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        m = json.loads((OUTPUT / r / "model.json").read_text())
        rows.append(
            f"| {r} | {m['epoch']} | {m['fit_counts'][0]} / {m['fit_counts'][1]} | {d['tp'][0]} → {d['tp'][1]} | {d['fp'][0]} → {d['fp'][1]} | {d['bits']} | {d['classes']} |"
        )
    return text + "\n".join(rows) + "\n"


if __name__ == "__main__":
    periods, scores = analyze(load_split(sys.argv[1], "train"))
    diag = {}
    for r in GRID:
        with np.load(OUTPUT / r / "val.npz") as z:
            diag[r] = diagnostic(z)
    (OUTPUT / "comparison.json").write_text(
        json.dumps(
            {"periods": periods, "scores": scores, "diagnostics": diag}, indent=2
        )
    )
    (OUTPUT / "report.md").write_text(render(periods, scores, diag))
