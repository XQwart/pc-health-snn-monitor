"""Reproduce the original sixteen scores and compare both gain searches."""

import json
import sys

import numpy as np
from forecast_data import load_split
from temporal_report import collect, compare, intervals, report
from temporal_strong_gain import ALL, GRID, MODELS, PREVIOUS, ROOT, SOURCES


def analyze(raw):
    periods, data = collect(raw, ROOT, ALL)
    scores = compare(data, ALL)
    previous = json.loads((PREVIOUS / "comparison.json").read_text())
    for reference in ("fixed", "combined", "strong", "selective_strong"):
        ci = intervals(data, reference=ALL.index(reference))
        for name, (lo, hi) in zip(ALL, ci, strict=True):
            if reference == "fixed":
                scores[name]["fixed_ci"] = [lo, hi]
            else:
                scores[name][reference + "_minus_model_ci"] = [-hi, -lo]
    if periods != previous["periods"] or any(
        scores[k] != previous["scores"][k] for k in MODELS
    ):
        raise ValueError("the sixteen archived results changed")
    for reference in SOURCES:
        ci = intervals(data, reference=ALL.index(reference))
        for name, (lo, hi) in zip(ALL, ci, strict=True):
            scores[name][reference + "_minus_model_ci"] = [-hi, -lo]
    return periods, scores


def render(periods, scores):
    text = (
        report(periods, scores)
        .replace("Временная проверка Global WTA", "Коэффициент Strong в Soft WTA")
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv18.md")
    )
    rows = [
        "",
        "## Сравнение обеих настроек Strong",
        "",
        "Δ = Macro-F1 модели с подбором коэффициента минус Macro-F1 модели в строке. Интервалы парные, без поправки на множественные сравнения.",
        "",
        "| Вариант | Δ original_gain [95%] | Δ balanced_gain [95%] |",
        "|---|---:|---:|",
    ]
    for k, s in scores.items():
        cells = []
        for g in SOURCES:
            lo, hi = s[g + "_minus_model_ci"]
            cells.append(
                f"{scores[g]['primary'] - s['primary']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            )
        rows.append(f"| {k} | " + " | ".join(cells) + " |")
    for g, (parent, _) in SOURCES.items():
        rows += [
            "",
            f"## {g} относительно {parent}",
            "",
            "| Запуск | Коэффициент до → после | Δ cal к исходному | Δ cal к g = 0 | Δ Macro-F1 val | Изменено классов на val |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        delta = (
            np.array(scores[g]["fold_seed"]) - np.array(scores[parent]["fold_seed"])
        ).ravel()
        for r, v in zip(GRID, delta, strict=True):
            m = json.loads((ROOT / r / "cal.json").read_text())[g]
            a, b = m["before"], m["after"]
            with np.load(ROOT / r / "val.npz") as z:
                changed = int(np.sum(z[g] != z[parent]))
                if a == b and changed:
                    raise ValueError("predictions changed at original gain")
            rows.append(
                f"| {r} | {a} → {b} | {m['macro_f1'][b] - m['macro_f1'][a]:+.4f} | {m['macro_f1'][b] - m['macro_f1'][0]:+.4f} | {v:+.4f} | {changed} |"
            )
    return text + "\n".join(rows) + "\n"


if __name__ == "__main__":
    periods, scores = analyze(load_split(sys.argv[1], "train"))
    (ROOT / "report.md").write_text(render(periods, scores))
    (ROOT / "comparison.json").write_text(
        json.dumps({"periods": periods, "scores": scores}, indent=2)
    )
