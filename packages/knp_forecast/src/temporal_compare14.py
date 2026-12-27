"""Paired comparison of balanced + selective Heating with the frozen thirteen."""

import json
import sys

import numpy as np
from forecast_data import load_split
from temporal_combined import ALL, DEST, GRID, MODELS, ROOT
from temporal_report import collect, compare, intervals, report


def analyze(raw):
    periods, data = collect(raw, ROOT, MODELS)
    scores = compare(data, MODELS)
    previous = json.loads((DEST / "comparison.json").read_text())
    for name, ci in zip(
        MODELS, intervals(data, reference=MODELS.index("fixed")), strict=True
    ):
        scores[name]["fixed_ci"] = ci
    if periods != previous["periods"] or any(
        scores[k] != previous["scores"][k] for k in ALL
    ):
        raise ValueError("archived scores changed")
    for name, ci in zip(
        MODELS, intervals(data, reference=MODELS.index("combined")), strict=True
    ):
        scores[name]["combined_minus_model_ci"] = [-ci[1], -ci[0]]
    return periods, scores


def render(periods, scores):
    text = (
        report(periods, scores)
        .replace(
            "Временная проверка Global WTA", "Balanced Heating с выборочной калибровкой"
        )
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv14.md")
    )
    rows = [
        "",
        "## Новая модель относительно каждой предыдущей",
        "",
        "Δ = Macro-F1 combined минус Macro-F1 указанной модели. Интервалы парные, без поправки на множественные сравнения.",
        "",
        "| Вариант | Δ | 95% интервал | Побед combined из 9 |",
        "|---|---:|---:|---:|",
    ]
    new = scores["combined"]
    for k, s in scores.items():
        if k == "combined":
            continue
        lo, hi = s["combined_minus_model_ci"]
        wins = int(np.sum(np.array(new["fold_seed"]) > np.array(s["fold_seed"])))
        rows.append(
            f"| {k} | {new['primary'] - s['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {wins} |"
        )
    rows += [
        "",
        "## Калибровка Heating",
        "",
        "Показаны два порога нейронов и граница разности голосов. Последний столбец показывает число прогнозов на val, изменившихся относительно Balanced Heating.",
        "",
        "| Запуск | До | После | Δ Macro-F1 cal | Изменено на val |",
        "|---|---|---|---:|---:|",
    ]
    for r in GRID:
        info = json.loads((ROOT / r / "cal.json").read_text())
        delta = info["selected"]["macro_f1"] - info["base"]["macro_f1"]
        with np.load(ROOT / r / "val.npz") as z:
            changed = int(np.sum(z["combined"] != z["balanced"]))
        rows.append(
            f"| {r} | {info['before']} | {info['after']} | {delta:+.4f} | {changed} |"
        )
    return text + "\n".join(rows) + "\n"


if __name__ == "__main__":
    periods, scores = analyze(load_split(sys.argv[1], "train"))
    (ROOT / "comparison.json").write_text(
        json.dumps({"periods": periods, "scores": scores}, indent=2)
    )
    (ROOT / "report.md").write_text(render(periods, scores))
