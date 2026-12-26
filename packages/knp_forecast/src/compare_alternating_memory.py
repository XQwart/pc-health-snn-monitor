"""Paired evaluation of alternating and single-stream KNP training."""

import numpy as np
from alternating_memory import DUAL
from compare_dual_memory import LABELS, MODELS, class_tables, previous, read
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from train_tree10 import NODES

KEYS = [*MODELS, "original", "swapped", "alternating"]
TITLES = [*LABELS, "Dual → исходная", "Alt → Dual", "Alt"]


def paired(out, r, split):
    a = previous(r, split)
    for folder, keys in [
        (DUAL / r, ("dual", "original")),
        (out, ("swapped", "alternating")),
    ]:
        with np.load(folder / f"{split}_predictions.npz") as z:
            for k in ("timestamps", "y"):
                np.testing.assert_array_equal(a[k], z[k])
            a.update({k: z[k] for k in keys})
    return a


def compare(root):
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        out = root / r
        m = read(out / "model.json")
        log = read(out / "metrics.json")
        diag[r] = {
            "epochs": [m["wta_epoch"], *[m["nodes"][key]["epoch"] for key in NODES]],
            "cal": m["cal_macro"],
            "silent": log["val"]["silent"],
            "wta_silent": log["val"]["wta_silent"],
            "n": log["val"]["checked"],
        }
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = paired(out, r, split)
            if log[split]["mismatches"] or log[split]["checked"] != len(a["y"]):
                raise ValueError(f"unverified {r} {split}")
            checked += len(a["y"])
            raw += log[split]["raw_windows"]
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in KEYS]
            if split == "val" and r in RUNS[:3]:
                folds.append(a)
    for split in ["val", "test"]:
        rows["f60 mean " + split] = np.mean(
            [rows[r + " " + split] for r in RUNS[2:]], 0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in folds]) for k in folds[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in KEYS}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in KEYS]
    archive = read(DUAL / "comparison.json")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[:-2], archive["macro_f1"][key][:-2], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, KEYS)
    changed = a["soft"] != a["alternating"]
    fixed = int((changed & (a["alternating"] == y)).sum())
    lost = int((changed & (a["soft"] == y)).sum())
    dump(
        root / "comparison.json",
        {
            "columns": KEYS,
            "macro_f1": rows,
            "pooled": pooled,
            "ci95": ci,
            "diagnostics": diag,
            "checked": checked,
            "raw": raw,
            "vs_soft": {"changed": int(changed.sum()), "fixed": fixed, "lost": lost},
        },
    )
    lines = [
        "# Alternating Memory Training + Soft Hierarchical WTA",
        "",
        "Задача — прогноз класса нагрева CPU на следующей минуте. В каждом из пяти запусков глобальная ветвь и четыре бинарные группы обучены с нуля в KNP CPU. На эпохах 1, 3 и 5 использованы исходные спайки памяти, на 2 и 4 — спайки Dual. Калибровка и прогноз Alt используют исходную память.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(TITLES) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"В pooled объединены {len(y)} непересекающихся окон seed 0 из отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации f60. Тест предшествует обучению и уже использовался при сравнении архитектур.",
        "",
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global до и после повторной калибровки. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Во всех трёх случаях слой отключён после обучения.",
        "",
        "Dual → исходная и Alt → Dual — контроли с заменой входных спайков при прогнозе без изменения весов, порогов и коэффициентов. Они рассчитаны по спайкам памяти. Основная пара для проверки гипотезы — Alt и Soft.",
        "",
        "## Изменение на объединённой валидации",
        "",
        "Из Macro-F1 Alt вычтен результат каждой альтернативы. Приближённые 95%-е интервалы получены парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        "| Сравнение | Δ Macro-F1 | 95% ДИ |",
        "|---|---:|---|",
    ]
    for k in ["soft", "dual", "original", "swapped"]:
        lo, hi = ci[k]
        delta = pooled["alternating"]["macro_f1"] - pooled[k]["macro_f1"]
        lines.append(
            f"| Alt минус {TITLES[KEYS.index(k)]} | {delta:+.4f} | от {lo:+.5f} до {hi:+.5f} |"
        )
    lines += [
        "",
        f"Относительно Soft изменено решений — {int(changed.sum())}, исправлено ошибок — {fixed}, потеряно верных ответов — {lost}.",
        "",
    ]
    lines += class_tables(pooled, KEYS, TITLES)
    lines += [
        "## Выбор эпох и активность Alt",
        "",
        "В столбце эпох перечислены Global, Heating, Strong, Low и High. После первой эпохи веса совпадают с Soft. Начиная со второй эпохи на весах уже могло сказаться чередование. Последние столбцы показывают число валидационных окон без спайков у 50 и 130 нейронов до выбора победителя.",
        "",
        "| Запуск | Эпохи | Macro-F1 cal | Окон | Молчит Global | Молчит вся голова |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        lines.append(
            f"| {r} | {', '.join(map(str, d['epochs']))} | {d['cal']:.4f} | {d['n']} | {d['wta_silent']} | {d['silent']} |"
        )
    lines += [
        "",
        "## Проверка и воспроизведение",
        "",
        f"Проверено {checked} прогнозов с учётом повторов по seed. Из них от исходной телеметрии — {raw}. Все решения KNP совпали с расчётом по сохранённым признакам.",
        "",
        "[Протокол и выводы](../../docs/alternating_memory.md) · [Метрики JSON](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
