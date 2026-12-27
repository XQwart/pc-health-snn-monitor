"""Audit the calibration funnel and compare 19 candidates on matched periods."""

import json
import sys

import numpy as np
from forecast_data import load_split
from run_selective_heating import EPS, alarms, macro
from temporal_joint_gain import ALL, GRID, MODELS, PAIRS, PREVIOUS, ROOT, choose
from temporal_report import collect, compare, intervals, report


def analyze(raw):
    periods, data = collect(raw, ROOT, MODELS)
    scores = compare(data, MODELS)
    previous = json.loads((PREVIOUS / "comparison.json").read_text())
    for reference in (
        "fixed",
        "combined",
        "strong",
        "selective_strong",
        "original_gain",
        "balanced_gain",
    ):
        ci = intervals(data, reference=MODELS.index(reference))
        for name, (lo, hi) in zip(MODELS, ci, strict=True):
            if reference == "fixed":
                scores[name]["fixed_ci"] = [lo, hi]
            else:
                scores[name][reference + "_minus_model_ci"] = [-hi, -lo]
    if periods != previous["periods"] or any(
        scores[k] != previous["scores"][k] for k in ALL
    ):
        raise ValueError("the archived results changed")
    for name, (lo, hi) in zip(
        MODELS, intervals(data, reference=MODELS.index("joint_gain")), strict=True
    ):
        scores[name]["joint_minus_model_ci"] = [-hi, -lo]
    return periods, scores


def diagnostic(r):
    m = json.loads((ROOT / r / "cal.json").read_text())
    i = PAIRS.index(tuple(m["before"]["pair"]))
    with np.load(ROOT / r / "grid.npz") as z:
        np.testing.assert_array_equal(z["pairs"], PAIRS)
        cm = z["confusion"]
        best, valid = choose(cm, i)
        np.testing.assert_array_equal(z["eligible"], valid)
        np.testing.assert_array_equal(PAIRS[best], m["after"]["pair"])
    blocks = macro(cm)
    pooled = macro(cm.sum(1))
    fp = alarms(cm.sum(1))
    gain = pooled > pooled[i] + EPS
    stable = (
        gain
        & (blocks.mean(1) > blocks[i].mean() + EPS)
        & ((blocks >= blocks[i] - EPS).sum(1) >= 3)
    )
    np.testing.assert_array_equal(valid, stable & (fp <= fp[i]).all(1))
    with np.load(ROOT / r / "val.npz") as z:
        changed = int((z["joint_gain"] != z["original_gain"]).sum())
        if best == i and changed:
            raise ValueError("unchanged gains must reproduce parent")
    return {
        **m,
        "improved": int(gain.sum()),
        "stable": int(stable.sum()),
        "changed": changed,
    }


def render(periods, scores, diag):
    text = (
        report(periods, scores)
        .replace(
            "Временная проверка Global WTA",
            "Совместный подбор коэффициентов Heating и Strong",
        )
        .replace("../../docs/temporal_cv.md", "../../docs/temporal_cv19.md")
    )
    rows = [
        "",
        "## Сравнение с предыдущими моделями",
        "",
        "Δ = Macro-F1 joint_gain минус Macro-F1 модели в строке. Интервалы парные, без поправки на множественные сравнения.",
        "",
        "| Вариант | Δ | 95% интервал | Побед / ничьих / поражений |",
        "|---|---:|---:|---:|",
    ]
    new = scores["joint_gain"]
    for k, s in scores.items():
        if k == "joint_gain":
            continue
        lo, hi = s["joint_minus_model_ci"]
        delta = np.array(new["fold_seed"]) - np.array(s["fold_seed"])
        rows.append(
            f"| {k} | {new['primary'] - s['primary']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(delta > 0).sum()} / {(delta == 0).sum()} / {(delta < 0).sum()} |"
        )
    rows += [
        "",
        "## Выбор на cal относительно original_gain",
        "",
        "В паре первым указан Heating, вторым Strong. Три числа отбора показывают, сколько из 289 пар осталось после проверки общего Macro-F1, устойчивости на блоках и лимита ложных тревог. FP указаны для +3 и +6 °C на всём cal.",
        "",
        "| Запуск | Пара до → после | Отбор | Худший блок до → после | FP до → после | Δ Macro-F1 val | Изменено классов |",
        "|---|---|---|---|---|---:|---:|",
    ]
    delta = (
        np.array(new["fold_seed"]) - np.array(scores["original_gain"]["fold_seed"])
    ).ravel()
    for r, v in zip(GRID, delta, strict=True):
        m = diag[r]
        a, b = m["before"], m["after"]
        rows.append(
            f"| {r} | {a['pair']} → {b['pair']} | {m['improved']} / {m['stable']} / {m['eligible']} | {min(a['blocks']):.4f} → {min(b['blocks']):.4f} | {a['fp']} → {b['fp']} | {v:+.4f} | {m['changed']} |"
        )
    return text + "\n".join(rows) + "\n"


if __name__ == "__main__":
    periods, scores = analyze(load_split(sys.argv[1], "train"))
    diag = {r: diagnostic(r) for r in GRID}
    (ROOT / "report.md").write_text(render(periods, scores, diag))
    (ROOT / "comparison.json").write_text(
        json.dumps(
            {"periods": periods, "scores": scores, "diagnostics": diag}, indent=2
        )
    )
