"""Audit 100 KNP fits and estimate paired sensitivity to specialist initialization."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from compare_single_specialist import KEYS, LABELS, NEW, REF, SMALL
from compare_specialist_wta import interventions
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump, summary
from evaluate_specialist_seeds import calibrate, segment, splits
from expansion256 import initialize_head
from run_specialist_seeds import SEEDS, WIDTHS, location
from run_specialist_wta import BASE, features
from single_specialist import margin, route

PREVIOUS = Path("runs/single_specialist_full/comparison.json")
POOLED, VAL, TEST = "pooled seed0", "f60 mean val", "f60 mean test"
MAIN = [POOLED, VAL, TEST]
MODELS = ["A20", "A64"]


@lru_cache(maxsize=5)
def counts(r):
    _, y = features(BASE / r, "fit")
    return np.bincount(y, minlength=5)[2:4]


def audit(root, seed, r, width):
    folder = location(root, seed, r, width)
    log = read(folder / "training.json")
    if not (
        log["seed"] == seed
        and log["from_scratch"]
        and log["ticks"] == 10
        and log["fanin"] == 116
        and log["fit_windows"] == counts(r).sum()
        and [row["epoch"] for row in log["epochs"]] == list(range(1, 6))
        and all(
            row["matched_relays"] and row["final_teacher_reset"] and row["changed"]
            for row in log["epochs"]
        )
    ):
        raise ValueError(f"{folder}: incomplete training")
    np.testing.assert_array_equal(
        log["positive_counts"], np.repeat(counts(r), width // 2)
    )
    w, mask = initialize_head(seed, width)
    with np.load(folder / "initial.npz") as init:
        np.testing.assert_array_equal(init["weights"], w)
        np.testing.assert_array_equal(init["head_mask"], mask)
    graph, model, b, u = calibrate(root, seed, r, width)
    if read(folder / "model.json") != model:
        raise ValueError(f"{folder}: calibration mismatch")
    np.testing.assert_equal(
        asdict(ah.load_altai_spec(folder / "specialist.npz")), asdict(graph)
    )
    choice = model["calibration"]
    selected = choice["selected"]
    metrics = read(folder / "metrics.json")
    answers = {}
    with np.load(folder / "decisions.npz") as z:
        for s in splits(r):
            a = segment(r, s)
            diff = margin(a.inputs, b, u)
            expected = route(a.votes[a.indices], diff, selected["gates"])
            for key, arr in [
                ("indices", a.indices),
                ("timestamps", a.timestamps[a.indices]),
                ("pred", expected),
                ("margin", diff),
            ]:
                np.testing.assert_array_equal(z[s + "_" + key], arr)
            p = a.restore(z[s + "_pred"])
            if metrics[s] != summary(p, a.labels) | {
                "knp_checked": len(expected),
                "mismatches": 0,
            }:
                raise ValueError(f"{folder}: inconsistent {s} metrics")
            answers[r + " " + s] = p
    return answers, {
        "epoch": choice["epoch"],
        "width": selected["width"],
        "changes_cal": selected["changed"],
    }


def reference():
    samples = {}
    for r in RUNS:
        for s in splits(r):
            a = segment(r, s)
            samples[r + " " + s] = (a.labels, a.baseline)
            if r in RUNS[3:]:
                earlier = segment(RUNS[2], s)
                np.testing.assert_array_equal(a.timestamps, earlier.timestamps)
                np.testing.assert_array_equal(a.labels, earlier.labels)
    if not np.all(
        np.diff(np.concatenate([segment(r, "val").timestamps for r in RUNS[:3]])) > 0
    ):
        raise ValueError("overlapping validation folds")
    return samples


def aggregate(samples):
    """Compute pooled F1 from disjoint windows; f60 means from scalar F1s."""
    pooled = np.concatenate([np.column_stack(samples[r + " val"]) for r in RUNS[:3]])
    metrics = {name: summary(p, y) for name, (y, p) in samples.items()}
    metrics[POOLED] = summary(pooled[:, 1], pooled[:, 0])
    scores = {name: m["macro_f1"] for name, m in metrics.items()}
    for split, name in [("val", VAL), ("test", TEST)]:
        scores[name] = float(np.mean([scores[r + " " + split] for r in RUNS[2:]]))
    return scores, metrics


def per_seed(root, seed, width, base):
    predictions = {}
    decisions = {}
    for r in RUNS:
        answers, decisions[r] = audit(root, seed, r, width)
        predictions.update(answers)
    samples = {name: (y, predictions[name]) for name, (y, _) in base.items()}
    scores, metrics = aggregate(samples)
    edits = {
        name: interventions(y, p, predictions[name]) for name, (y, p) in base.items()
    }
    for name, runs, split in [
        (POOLED, RUNS[:3], "val"),
        (VAL, RUNS[2:], "val"),
        (TEST, RUNS[2:], "test"),
    ]:
        edits[name] = {
            k: sum(edits[r + " " + split][k] for r in runs)
            for k in ("changed", "fixed", "lost")
        }
    return {
        "scores": scores,
        "gates": decisions,
        "edits": edits,
        "pooled": metrics[POOLED],
    }


def spread(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def paired(left, right):
    """Resample whole paired specialist seeds, conditional on the frozen data."""
    d = np.asarray(left) - np.asarray(right)
    draws = np.random.default_rng(42).integers(len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    return {
        "delta": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "wins": int((d > 1e-12).sum()),
        "ties": int((abs(d) <= 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
    }


def combinations(columns, target):
    """Exact empirical distribution when each frozen f60 base gets its own seed."""
    a, b, c = (np.asarray(x) for x in columns)
    means = (a[:, None, None] + b[None, :, None] + c[None, None, :]) / 3
    return {
        "count": int(means.size),
        "ge_044": int((means >= 0.44).sum()),
        "ge_previous": int((means >= target).sum()),
        "min": float(means.min()),
        "max": float(means.max()),
    }


def statistics(runs, baseline, target):
    result = {}
    for name, ref in baseline.items():
        by_model = {
            key: [row[key]["scores"][name] for row in runs.values()] for key in MODELS
        }
        stats = {
            key: spread(a) | {"vs_global": paired(a, ref)}
            for key, a in by_model.items()
        }
        stats["A64_vs_A20"] = paired(by_model["A64"], by_model["A20"])
        if name == TEST:
            for key, a in by_model.items():
                stats[key]["ge_044"] = sum(v >= 0.44 for v in a)
                stats[key]["ge_previous"] = sum(v >= target for v in a)
                stats[key]["independent"] = combinations(
                    [
                        [row[key]["scores"][r + " test"] for row in runs.values()]
                        for r in RUNS[2:]
                    ],
                    target,
                )
        result[name] = stats
    return result


def compare(root):
    previous = read(PREVIOUS)
    if previous["columns"] != KEYS:
        raise ValueError("archive columns changed")
    base = reference()
    scores, metrics = aggregate(base)
    for k, v in scores.items():
        np.testing.assert_allclose(v, previous["scores"][k][REF], rtol=0, atol=1e-12)
    target = previous["scores"][TEST][SMALL]
    runs = {}
    for seed in SEEDS:
        runs[str(seed)] = {f"A{w}": per_seed(root, seed, w, base) for w in WIDTHS}
        print("audited", seed, flush=True)
    stats = statistics(runs, scores, target)
    result = {
        "runs": runs,
        "global": scores,
        "global_pooled": metrics[POOLED],
        "previous": {k: previous["scores"][k] for k in MAIN},
        "stats": stats,
        "checked": len(SEEDS)
        * len(WIDTHS)
        * sum(len(segment(r, s).indices) for r in RUNS for s in splits(r)),
        "windows": len(SEEDS) * len(WIDTHS) * sum(len(y) for y, _ in base.values()),
    }
    dump(root / "comparison.json", result)
    report(root, result, previous)


def report(root, result, archive):
    stats = result["stats"]
    runs = result["runs"]
    previous = result["previous"]
    target = previous[TEST][SMALL]
    labels = {POOLED: "Общая валидация", VAL: "Валидация f60", TEST: "Тест f60"}
    lines = [
        "# Устойчивость A20 и A64 к начальной инициализации",
        "",
        "Десять новых инициализаций эксперта для каждой ширины. Для каждой пары зафиксированы одни и те же пять моделей Homeostatic Hidden + Global WTA. Проверяем, повторяется ли средний тест A20 с блочной калибровкой из [предыдущего запуска](../single_specialist_full/report.md).",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Оценка | Global | Прошлый A20 | Новый A20 | Прошлый A64 | Новый A64 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in MAIN:
        row = previous[name]
        lines.append(
            f"| {labels[name]} | {row[REF]:.4f} | {row[SMALL]:.4f} | {stats[name]['A20']['mean']:.4f} | {row[NEW]:.4f} | {stats[name]['A64']['mean']:.4f} |"
        )
    lines += [
        "",
        "Общая валидация объединяет 6 682 непересекающихся окна f40, f50 и f60 исходного seed 0. На f60 для каждого seed эксперта усредняются три значения Macro-F1 при разных исходных моделях. Затем берётся среднее по десяти seed эксперта. В прошлом запуске seed эксперта зависел от исходной модели.",
        "",
        "## Разброс по десяти инициализациям эксперта",
        "",
        "| Оценка | Модель | Среднее | Выборочное σ | Медиана | Мин. | Макс. | Выше / равно / ниже Global |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def tally(row):
        return " / ".join(str(row[k]) for k in ("wins", "ties", "losses"))

    for name in MAIN:
        for key in MODELS:
            st = stats[name][key]
            lines.append(
                f"| {labels[name]} | {key} | {st['mean']:.5f} | {st['sd']:.5f} | {st['median']:.5f} | {st['min']:.5f} | {st['max']:.5f} | {tally(st['vs_global'])} |"
            )
    lines += [
        "",
        "## Десять пар",
        "",
        "| Seed эксперта | Общая A20 | Общая A64 | Val f60 A20 | Val f60 A64 | Тест A20 | Тест A64 | Δ теста A64 − A20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, pair in runs.items():
        values = [pair[k]["scores"][name] for name in MAIN for k in MODELS]
        lines.append(
            f"| {seed} | "
            + " | ".join(f"{v:.5f}" for v in values)
            + f" | {values[-1] - values[-2]:+.5f} |"
        )
    lines += [
        "",
        "## Повторяемость тестового результата",
        "",
        f"Порог прошлого A20 равен {target:.8f}. Сравнение проводится до округления. Последние два столбца перебирают все 10³ сочетаний, когда каждой из трёх основ f60 независимо назначается один из десяти seed эксперта. Это повторное использование тех же прогнозов, всего выполнено по 30 обучений каждой ширины на f60.",
        "",
        "| Модель | ≥0,44 из 10 | ≥ прошлого A20 из 10 | ≥0,44 из 1 000 сочетаний | ≥ прошлого A20 из 1 000 сочетаний |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in MODELS:
        s = stats[TEST][key]
        extra = s["independent"]
        lines.append(
            f"| {key} | {s['ge_044']} | {s['ge_previous']} | {extra['ge_044']} | {extra['ge_previous']} |"
        )
    lines += [
        "",
        "## Парные разности",
        "",
        "Приближённые 95%-е интервалы для средних разностей получены бутстрэпом по десяти парным инициализациям эксперта, 10 000 повторов. Все отрезки одного seed остаются вместе. Данные и базовые модели фиксированы. Эти интервалы не описывают перенос на новый период.",
        "",
        "| Оценка | Разность | Средняя Δ | 95%-й интервал | Выше / равно / ниже |",
        "|---|---|---:|---:|---:|",
    ]
    for name in MAIN:
        s = stats[name]
        for label, p in [
            ("A20 − Global", s["A20"]["vs_global"]),
            ("A64 − Global", s["A64"]["vs_global"]),
            ("A64 − A20", s["A64_vs_A20"]),
        ]:
            lo, hi = p["ci95"]
            lines.append(
                f"| {labels[name]} | {label} | {p['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {tally(p)} |"
            )
    lines += [
        "",
        "## Что зависит от исходной сети",
        "",
        "Для A20 и A64 приведены средняя Macro-F1 и выборочное стандартное отклонение по десяти seed эксперта. Два последних столбца показывают, сколько раз эксперт отключался на cal.",
        "",
        "| Отрезок | Global | A20 | A64 | Выкл. A20 | Выкл. A64 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in RUNS:
        off = [
            sum(pair[k]["gates"][r]["width"] is None for pair in runs.values())
            for k in MODELS
        ]
        for split in splits(r):
            name = r + " " + split
            values = [
                f"{stats[name][k]['mean']:.5f} ± {stats[name][k]['sd']:.5f}"
                for k in MODELS
            ]
            lines.append(
                f"| {name} | {result['global'][name]:.5f} | {values[0]} | {values[1]} | {off[0]} | {off[1]} |"
            )
    lines += [
        "",
        "## Изменения прогнозов Global",
        "",
        "Суммы по всем применениям моделей с повторами одних и тех же минут. Изменение неверного ответа на другой неверный учитывается только в числе изменений.",
        "",
        "| Выборка | Модель | Изменено | Исправлено | Потеряно верных | Инициализаций без изменений из 10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in MAIN:
        for k in MODELS:
            rows = [pair[k]["edits"][name] for pair in runs.values()]
            c, f, l = [
                sum(row[field] for row in rows)
                for field in ("changed", "fixed", "lost")
            ]
            lines.append(
                f"| {labels[name]} | {k} | {c} | {f} | {l} | {sum(row['changed'] == 0 for row in rows)} |"
            )
    lines += [
        "",
        "## Классы на общей валидации",
        "",
        "Средние по десяти инициализациям. Последние три числа — обнаруженные события, ложные тревоги и пропуски при границе 3 °C. Прогнозы классов 0, 1 и 4 остаются без изменений.",
        "",
        "| Модель | F1 <0,5 | F1 0,5–1,5 | F1 1,5–3 | F1 3–6 | F1 ≥6 | Accuracy | ≥3 °C TP / FP / FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ["Global", *MODELS]:
        rows = (
            [result["global_pooled"]]
            if k == "Global"
            else [pair[k]["pooled"] for pair in runs.values()]
        )
        values = np.mean([[*m["class_f1"], m["class_accuracy"]] for m in rows], axis=0)
        events = [
            np.mean([m["3"][field] for m in rows]) for field in ("tp", "fp", "fn")
        ]
        lines.append(
            f"| {k} | "
            + " | ".join(f"{v:.4f}" for v in values)
            + " | "
            + " / ".join(f"{v:.1f}" for v in events)
            + " |"
        )
    lines += [
        "",
        "## История сравнений",
        "",
        "Архивные строки взяты из предыдущего отчёта. В них использовались прежние инициализации. Строки с десятью новыми seed выделены отдельно. Тест предшествует обучающему периоду и уже многократно использовался.",
        "",
        "| Вариант | Общая валидация | Валидация f60 | Тест f60 |",
        "|---|---:|---:|---:|",
    ]
    for i, label in enumerate(LABELS):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{archive['macro_f1'][n][i]:.4f}" for n in MAIN)
            + " |"
        )
    lines.append(
        "| A20 по блокам, прошлый | "
        + " | ".join(f"{previous[n][SMALL]:.4f}" for n in MAIN)
        + " |"
    )
    for k in MODELS:
        lines.append(
            f"| **{k}, 10 seed** | "
            + " | ".join(f"{stats[n][k]['mean']:.4f}" for n in MAIN)
            + " |"
        )
    lines += [
        "",
        "## Проверки",
        "",
        f"Всего {result['windows']} прогнозов с повторами по seed и ширине. Все {result['checked']} решений с исходным классом 2 или 3 проверены в KNP CPU по сохранённым признакам. Остальные ответы взяты из проверенного Global. Сверены начальные маски, журналы пяти эпох, выбор на cal, сохранённые графы, метки и метрики. Физическая AltAI не использовалась.",
        "",
        "[Протокол и выводы](../../docs/specialist_seeds.md) · [Результаты в JSON](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
