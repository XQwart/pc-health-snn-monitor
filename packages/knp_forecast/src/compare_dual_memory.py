"""Rebuild paired tables directly from archived decisions, without raw data."""

import json
from pathlib import Path

import numpy as np
from compare_competitive256 import paired_predictions
from compare_homeostatic256 import BASE, NAMES
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary

MODELS = [*NAMES, "homeosoft", "soft_retuned", "joint", "dual"]
LABELS = [
    "Ordinal",
    "WTA",
    "Гибрид",
    "Дерево",
    "Soft",
    "ON/OFF",
    "Hidden + дерево",
    "Top-2",
    "Без Hidden",
    "Без Hidden¹",
    "Гомеостаз",
    "Hidden + Soft",
    "Без Hidden²",
    "Joint Soft",
    "Dual",
]
CONTROLS = ["original", "fast_only", "slow_only"]


def read(path):
    return json.loads(path.read_text())


def previous(r, split):
    a = paired_predictions(BASE, r, split)
    for folder, mapping in [
        (
            "homeostatic256_full",
            {"homeo": "global_wta", "retuned": "retuned", "zero_hidden": "zero_hidden"},
        ),
        ("homeosoft256_full", {"homeosoft": "homeosoft", "soft_retuned": "retuned"}),
        ("soft_joint_full", {"joint": "joint"}),
    ]:
        with np.load(Path("runs") / folder / r / f"{split}_predictions.npz") as z:
            for k in ("timestamps", "y"):
                np.testing.assert_array_equal(a[k], z[k])
            a.update({key: z[value] for key, value in mapping.items()})
    return {k: a[k] for k in ["timestamps", "y", *MODELS[:-1]]}


def compare(root):
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        folder = root / r
        log = read(folder / "metrics.json")
        act = read(folder.parent / "activity.json")["val"]
        model = read(folder / "model.json")
        diag[r] = {
            **act,
            "head_silent": log["val"]["silent"],
            "wta_silent": log["val"]["wta_silent"],
            "epoch": model["wta_epoch"],
            "gains": model["gains"],
            "cal": model["cal_macro"],
        }
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = previous(r, split)
            with np.load(folder / f"{split}_predictions.npz") as z:
                for k in ("timestamps", "y"):
                    np.testing.assert_array_equal(a[k], z[k])
                a.update({k: z[k] for k in ["dual", *CONTROLS]})
            if log[split]["checked"] != len(a["y"]) or log[split]["mismatches"]:
                raise ValueError(f"unverified {r} {split}")
            checked += len(a["y"])
            raw += log[split]["raw_windows"]
            rows[r + " " + split] = [
                summary(a[k], a["y"])["macro_f1"] for k in MODELS + CONTROLS
            ]
            if split == "val" and r in RUNS[:3]:
                folds.append(a)
    for split in ("val", "test"):
        rows["f60 mean " + split] = np.mean(
            [rows[r + " " + split] for r in RUNS[2:]], axis=0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in folds]) for k in folds[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in MODELS + CONTROLS}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in MODELS + CONTROLS]
    archive = read(Path("runs/homeostatic256_full/comparison.json"))
    for name, row in rows.items():
        np.testing.assert_allclose(
            row[: len(NAMES)], archive["macro_f1"][name], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, [*MODELS[:-1], *CONTROLS, "dual"])
    delta = pooled["dual"]["macro_f1"] - pooled["soft"]["macro_f1"]
    changed = a["dual"] != a["soft"]
    fixed = int((changed & (a["dual"] == y)).sum())
    lost = int((changed & (a["soft"] == y)).sum())
    dump(
        root / "comparison.json",
        {
            "columns": MODELS + CONTROLS,
            "macro_f1": rows,
            "pooled": pooled,
            "ci95": ci,
            "checked": checked,
            "raw": raw,
            "diagnostics": diag,
            "vs_soft": {
                "changed": int(changed.sum()),
                "fixed": fixed,
                "lost": lost,
                "delta": delta,
            },
        },
    )
    lines = [
        "# Dual-Timescale Memory + Soft Hierarchical WTA",
        "",
        "Прогноз нагрева CPU на следующую минуту. В каждой из пяти моделей заново обучены глобальная ветвь и четыре бинарные группы по пять эпох Resource STDP в KNP CPU. У исходной Soft и Dual совпадают кодировщик, число нейронов и связей, начальные веса головы, правила калибровки и разбиения. Различаются параметры 168 из 336 нейронов памяти.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(MODELS),
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.4f}" for v in row[: len(MODELS)]) + " |"
        )
    lines += [
        "",
        f"В pooled объединены {len(y)} непересекающихся окон seed 0 из отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации f60. Внешний тест предшествует обучению и уже использовался при сравнении архитектур.",
        "",
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global. В первом случае сохранены пороги, во втором они настроены повторно. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Во всех трёх случаях слой отключён после обучения.",
        "",
        f"Изменение Dual относительно Soft на объединённой валидации составило {delta:+.4f}. Приближённый 95%-й интервал от {ci['soft'][0]:+.4f} до {ci['soft'][1]:+.4f} получен парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях. Изменено решений — {int(changed.sum())}, исправлено ошибок — {fixed}, потеряно верных ответов — {lost}.",
        "",
    ]
    lines += class_tables(pooled, MODELS, LABELS)
    lines += [
        "## Проверка вклада памяти",
        "",
        "Macro-F1 с фиксированными весами и порогами Dual. В столбце «Исходная память» подставлены спайки памяти исходной Soft. В двух следующих столбцах отключена одна из групп Dual. Контроли рассчитаны по спайкам без дообучения.",
        "",
        "| Отрезок | Исходная память | Только быстрая | Только медленная | Dual |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.4f}" for v in [*row[-3:], row[-4]]) + " |"
        )
    lines += [
        "",
        "## Активность на валидации",
        "",
        "Для двух групп показано среднее число спайков на окно. «До» относится к тем же знаковым каналам исходной памяти. В последних столбцах указано число окон без спайков у всех 50 или всех 130 нейронов до выбора победителя.",
        "",
        "| Запуск | Окон | Изменились спайки | Быстрая | До | Медленная | Молчит WTA | Молчит вся голова |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        lines.append(
            f"| {r} | {d['windows']} | {d['changed']} | {d['fast']:.2f} | {d['original_signed']:.2f} | {d['slow']:.2f} | {d['wta_silent']} | {d['head_silent']} |"
        )
    lines += [
        "",
        "## Метод и запуск",
        "",
        f"Проверено {checked} прогнозов с учётом повторов по seed. Из них от исходной телеметрии — {raw}. Все решения KNP совпали с расчётом по сохранённым спайкам. Проверка проводилась на CPU.",
        "",
        "[Архитектура и воспроизведение](../../docs/dual_memory.md) · [Подробные метрики](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


def class_tables(pooled, models, labels):
    lines = [
        "## Скачки на объединённых окнах",
        "",
        "| Модель | ≥3 °C верно / ложно / пропущено | ≥6 °C верно / ложно / пропущено |",
        "|---|---|---|",
    ]
    for k, label in zip(models, labels):
        p = pooled[k]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{d['tp']} / {d['fp']} / {d['fn']}" for d in (p["3"], p["4"]))
            + " |"
        )
    lines += [
        "",
        "## F1 каждого класса на объединённых окнах",
        "",
        "| Модель | <0,5 °C | 0,5–1,5 °C | 1,5–3 °C | 3–6 °C | ≥6 °C | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, label in zip(models, labels):
        p = pooled[k]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{v:.4f}" for v in [*p["class_f1"], p["class_accuracy"]])
            + " |"
        )
    lines += [
        "",
        f"## Матрица ошибок {labels[-1]}",
        "",
        "Строки обозначают истинный класс, столбцы — прогноз. Классы 0–4 идут по возрастанию нагрева.",
        "",
        "| Класс | 0 | 1 | 2 | 3 | 4 | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p = pooled[models[-1]]
    for i, row in enumerate(p["confusion_matrix"]):
        lines.append(
            f"| {i} | "
            + " | ".join(map(str, row))
            + f" | {p['class_precision'][i]:.4f} | {p['class_recall'][i]:.4f} |"
        )
    lines += [
        "",
    ]
    return lines
