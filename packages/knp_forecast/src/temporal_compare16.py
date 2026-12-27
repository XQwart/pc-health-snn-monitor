"""Paired validation against the fifteen frozen models and per-run cal audit."""

import json
import sys

import numpy as np
from forecast_data import load_split
from temporal_report import collect, compare, intervals, report
from temporal_selective_strong import ALL, GRID, MODELS, OUTPUT, ROOT


def analyze(raw):
    periods, data = collect(raw, ROOT, MODELS)
    scores = compare(data, MODELS)
    for reference in ("fixed", "combined", "strong", "selective_strong"):
        ci = intervals(data, reference=MODELS.index(reference))
        for name, (lo, hi) in zip(MODELS, ci, strict=True):
            if reference == "fixed":
                scores[name]["fixed_ci"] = [lo, hi]
            else:
                scores[name][reference + "_minus_model_ci"] = [-hi, -lo]
    prev = json.loads((OUTPUT / "comparison.json").read_text())
    if periods != prev["periods"] or any(
        {
            k: v
            for k, v in scores[name].items()
            if k != "selective_strong_minus_model_ci"
        }
        != prev["scores"][name]
        for name in ALL
    ):
        raise ValueError("archived scores changed")
    return periods, scores


def diagnostic(z):
    old, new = z["old_bit"], z["new_bit"]
    changed = z["strong"] != z["selective_strong"]
    if np.any(changed & (old == new)):
        raise ValueError("class changed without Strong")
    return {
        "bits": int((old != new).sum()),
        "classes": int(changed.sum()),
        "tp": [int(((z["y"] >= 3) & v).sum()) for v in (old, new)],
        "fp": [int((((z["y"] >= 1) & (z["y"] < 3)) & v).sum()) for v in (old, new)],
    }


def render(periods, scores, diag):
    text = (
        report(periods, scores)
        .replace(
            "Временная проверка Global WTA", "Выборочная калибровка Balanced Strong"
        )
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv16.md")
    )
    rows = [
        "",
        "## Сравнение с предыдущими моделями",
        "",
        "Δ = Macro-F1 selective_strong минус Macro-F1 указанной модели. Интервалы парные, без поправки на множественные сравнения.",
        "",
        "| Вариант | Δ | 95% интервал | Побед / ничьих / поражений |",
        "|---|---:|---:|---:|",
    ]
    new = scores["selective_strong"]
    for k, s in scores.items():
        if k == "selective_strong":
            continue
        lo, hi = s["selective_strong_minus_model_ci"]
        delta = np.array(new["fold_seed"]) - np.array(s["fold_seed"])
        rows.append(
            f"| {k} | {new['primary'] - s['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(delta > 0).sum()} / {(delta == 0).sum()} / {(delta < 0).sum()} |"
        )
    rows += [
        "",
        "## Калибровка Strong",
        "",
        "Тройки содержат порог для классов 1–2, порог для 3–4 и границу разности голосов. Два последних столбца показывают изменения на val относительно Balanced Strong.",
        "",
        "| Запуск | До | После | Δ Macro-F1 cal | Δ Macro-F1 val | Изменено решений Strong | Изменено классов |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    val = (np.array(new["fold_seed"]) - np.array(scores["strong"]["fold_seed"])).ravel()
    for r, delta in zip(GRID, val, strict=True):
        m = json.loads((ROOT / r / "cal.json").read_text())
        d = diag[r]
        rows.append(
            f"| {r} | {m['before']} | {m['after']} | {m['selected']['macro_f1'] - m['base']['macro_f1']:+.4f} | {delta:+.4f} | {d['bits']} | {d['classes']} |"
        )
    return text + "\n".join(rows) + "\n"


if __name__ == "__main__":
    periods, scores = analyze(load_split(sys.argv[1], "train"))
    diag = {}
    for r in GRID:
        with np.load(ROOT / r / "val.npz") as z:
            diag[r] = diagnostic(z)
    (ROOT / "comparison.json").write_text(
        json.dumps(
            {"periods": periods, "scores": scores, "diagnostics": diag}, indent=2
        )
    )
    (ROOT / "report.md").write_text(render(periods, scores, diag))
