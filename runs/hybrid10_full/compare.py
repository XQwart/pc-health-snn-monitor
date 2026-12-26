"""Recompute the paired comparison from saved predictions."""

import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
names = ["ordinal", "wta", "fallback", "hybrid"]
runs = ["f40/seed0", "f50/seed0", "f60/seed0", "f60/seed1", "f60/seed2"]


def read(path):
    return json.loads(path.read_text())


def matrix(y, p):
    return np.bincount(5 * y.astype(int) + p, minlength=25).reshape(5, 5)


def macro(m):
    n = m.sum(-1) + m.sum(-2)
    return (2 * np.diagonal(m, axis1=-2, axis2=-1) / np.maximum(n, 1)).mean(-1)


def metrics(m):
    result = {
        "macro_f1": float(macro(m)),
        "confusion": m.tolist(),
        "accuracy": float(m.trace() / m.sum()),
    }
    for k in [3, 4]:
        result[str(k)] = {
            "tp": int(m[k:, k:].sum()),
            "fp": int(m[:k, k:].sum()),
            "fn": int(m[k:, :k].sum()),
        }
    return result


data = {}
selected = {}
for run in runs:
    path = root / run
    assert read(path.parent / "memory_check.json")["mismatches"] == 0
    training = read(path / "training.json")
    assert training["from_scratch"] and len(training["epochs"]) == 5
    assert all(
        x["matched_relays"] and x["final_teacher_reset"] for x in training["epochs"]
    )
    sel = read(path / "model.json")["selection"]
    selected[run] = [sel["epoch"], sel["gains"]]
    scores = read(path / "metrics.json")
    for split in scores:
        with np.load(path / f"{split}_predictions.npz") as z:
            a = dict(z)
        assert np.all(np.diff(a["timestamps"].astype("int64")) > 0)
        for name in names:
            np.testing.assert_allclose(
                macro(matrix(a["y"], a[name])), scores[split][name]["macro_f1"]
            )
        data[run, split] = a
    for split in set(scores) - {"cal"}:
        check = read(path / "verification.json")[split]
        assert check["checked_head_windows"] == len(data[run, split]["y"])
        assert check["mismatches"] == check["reset_spikes"] == 0

future = [data[r, "val"] for r in runs[:3]]
ts = np.concatenate([a["timestamps"] for a in future]).astype("int64")
assert np.all(np.diff(ts) > 0)
for split in ["val", "test"]:
    for r in runs[3:]:
        for name in ["timestamps", "y", "ordinal"]:
            np.testing.assert_array_equal(
                data[r, split][name], data[runs[2], split][name]
            )
rng = np.random.default_rng(42)
draws = np.zeros((3000, 4, 5, 5), int)
totals = np.zeros((4, 5, 5), int)
for a in future:
    blocks = np.array(
        [
            [matrix(a["y"][i : i + 60], a[n][i : i + 60]) for n in names]
            for i in range(0, len(a["y"]), 60)
        ]
    )
    totals += blocks.sum(0)
    draws += blocks[rng.integers(len(blocks), size=(len(draws), len(blocks)))].sum(1)
pooled = {n: metrics(m) for n, m in zip(names, totals)}
ci = {}
for i, j in [(3, 1), (1, 0), (3, 0)]:
    ci[names[i] + " minus " + names[j]] = np.percentile(
        macro(draws[:, i]) - macro(draws[:, j]), [2.5, 97.5]
    ).tolist()
rows = {
    r + " " + s: [macro(matrix(a["y"], a[n])) for n in names]
    for (r, s), a in data.items()
    if s != "cal"
}
for s in ["val", "test"]:
    rows["f60 mean " + s] = np.mean([rows[r + " " + s] for r in runs[2:]], 0).tolist()
rows["pooled seed0"] = [pooled[n]["macro_f1"] for n in names]
(root / "comparison.json").write_text(
    json.dumps(
        {
            "selected": selected,
            "columns": names,
            "macro_f1": rows,
            "pooled": pooled,
            "paired_ci95": ci,
        },
        indent=2,
    )
    + "\n"
)
lines = [
    "# Прогноз нагрева CPU на минуту вперёд",
    "",
    "KNP CPU, пять эпох Resource STDP с нуля для каждой головы. Общая фиксированная память из 336 AltAILIF. У Ordinal четыре пороговых нейрона, у WTA пять групп по десять нейронов. На каждый снимок памяти отводится десять тактов голосования и один такт сброса. Хост передаёт спайки между двумя графами. В гибриде десять спайковых компараторов и пять выходных нейронов выбирают класс. При равенстве побеждает меньший индекс. Fallback использует Ordinal только при полном молчании WTA.",
    "",
    "## Macro-F1 по пяти классам",
    "",
    "| Разбиение | Ordinal | WTA | Fallback | Гибрид |",
    "|---|---:|---:|---:|---:|",
]
for key, row in rows.items():
    lines.append("| " + key + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
lines += [
    "",
    "f40, f50 и f60 используют первые 40, 50 и 60% ряда для обучения, следующие 20% для калибровки. Оценка на следующих непересекающихся интервалах 60–70%, 70–80% и 80–100%. Pooled объединяет предсказания seed 0 по всем "
    + str(len(ts))
    + " окнам. Среднее f60 рассчитано по трём инициализациям WTA на тех же окнах. Внешний test хронологически предшествует обучению и уже использовался в экспериментах.",
    "",
    "## Обнаружение нагрева на объединённых окнах",
    "",
    "| Голова | ≥3 °C TP / FP / FN | ≥6 °C TP / FP / FN |",
    "|---|---|---|",
]
for n, m in pooled.items():
    lines.append(
        "| "
        + n
        + " | "
        + " | ".join(" / ".join(map(str, m[k].values())) for k in ["3", "4"])
        + " |"
    )
lines += [
    "",
    "Приблизительные 95% интервалы разности Macro-F1. Парный бутстрэп, 3000 повторов, блоки по 60 окон внутри каждого отрезка, последний блок может быть короче. Оценка условна для обученных моделей и чувствительна к редким событиям.",
    "",
]
for k, (lo, hi) in ci.items():
    lines.append(f"- {k} [{lo:+.4f}, {hi:+.4f}]")
lines += [
    "",
    "## Калибровка и проверка",
    "",
    "На калибровочном участке выбирается эпоха по Macro-F1 квантованной WTA. В этой эпохе подбирается пара коэффициентов для суммы голосов WTA и числа совпадений четырёх битов Ordinal с кодом класса. Головы обучены независимо, коэффициенты объединения фиксированы после калибровки.",
    "",
]
for r, (epoch, g) in selected.items():
    lines.append(f"- {r} — эпоха {epoch}, коэффициенты {g[0]} и {g[1]}")
lines += [
    "",
    "Для всех val и test проверены предсказания KNP и спайки отдельных ветвей. Полный путь от исходных метрик дополнительно проверен на первых 128 окнах каждого такого участка. Расхождений нет. Физический чип не проверялся.",
    "",
    "Повтор из корня проекта в новый каталог",
    "",
    "    .venv-knp/bin/python packages/knp_forecast/src/run_hybrid10.py --output runs/repeat_hybrid10",
    "",
    "Для пересчёта таблиц положите compare.py в каталог результатов и запустите его через .venv-knp/bin/python. Для прогноза нужен NPZ с values[T,84] и строковым массивом metrics[84] в порядке ordinal/encoder.json. Каждый запуск начинает новый отрезок с пустой памятью.",
    "",
    "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/hybrid10_full/f60/seed0 --input telemetry.npz --output predicted.npz",
]
(root / "report.md").write_text("\n".join(lines) + "\n")
