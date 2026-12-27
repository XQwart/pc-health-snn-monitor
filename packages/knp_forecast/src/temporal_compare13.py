"""Combine cached forecasts only after exact checks on all nine validation periods."""

import json
import sys
from pathlib import Path

import numpy as np
from forecast_data import load_split
from temporal_cv import MODELS, OUT
from temporal_extra import DEST, EXTRA, GRID
from temporal_report import collect, compare, intervals, report

ALL = MODELS + EXTRA


def merge(source, dest):
    with np.load(source / "val.npz") as old:
        data = {k: old[k] for k in ("ts", "y", *MODELS)}
    for name in EXTRA:
        with np.load(dest / f"{name}.npz") as z:
            for field in ("ts", "y"):
                np.testing.assert_array_equal(data[field], z[field])
            data[name] = z["pred"]
    np.savez_compressed(dest / "val.npz", **data)


def render(periods, scores):
    text = (
        report(periods, scores)
        .replace("Временная проверка Global WTA", "Временная проверка 13 моделей")
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv13.md")
    )
    rows = [
        "",
        "## Сравнение с фиксированной α = 0,75",
        "",
        "Разности рассчитаны до округления. Интервалы получены на одних и тех же временных блоках для всех моделей и seed.",
        "",
        "| Вариант | Δ Macro-F1 | 95% интервал Δ | Худший фолд |",
        "|---|---:|---:|---:|",
    ]
    for k, s in scores.items():
        lo, hi = s["fixed_ci"]
        rows.append(
            f"| {k} | {s['primary'] - scores['fixed']['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {s['worst']:.4f} |"
        )
    return text + "\n".join(rows) + "\n"


def main(raw):
    for r in GRID:
        merge(OUT / r, DEST / r)
    periods, data = collect(raw, DEST, ALL)
    scores = compare(data, ALL)
    previous = json.loads((OUT / "comparison.json").read_text())
    if previous["periods"] != periods or any(
        scores[k] != previous["scores"][k] for k in MODELS
    ):
        raise ValueError("the original six results changed")
    for k, ci in zip(ALL, intervals(data, reference=ALL.index("fixed")), strict=True):
        scores[k]["fixed_ci"] = ci
    (DEST / "comparison.json").write_text(
        json.dumps({"periods": periods, "scores": scores}, indent=2)
    )
    (DEST / "report.md").write_text(render(periods, scores))


if __name__ == "__main__":
    main(load_split(Path(sys.argv[1]), "train"))
