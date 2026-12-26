"""Chronological comparison of Dual and its delayed readout."""

from pathlib import Path

import numpy as np
from compare_alternating_memory import KEYS, TITLES, paired
from compare_dual_memory import class_tables, read
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from train_tree10 import NODES

ALT = Path("runs/alternating_memory_full")
CONTROLS = ["no_1", "no_3", "no_delay"]
COLUMNS = [*KEYS, "delay", *CONTROLS]
NAMES = [*TITLES, "Delay"]
REFERENCES = {
    "dual": "Dual",
    "soft_retuned": "Hidden + Soft с отключённым Hidden и калибровкой",
    "original": "Dual → исходная",
    "soft": "Soft",
    "homeo": "Гомеостаз",
    "no_1": "Без задержки 1 мин",
    "no_3": "Без задержки 3 мин",
    "no_delay": "Без обеих задержек",
}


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
            a = paired(ALT / r, r, split)
            with np.load(out / f"{split}_predictions.npz") as z:
                for k in ("timestamps", "y"):
                    np.testing.assert_array_equal(a[k], z[k])
                a.update({k: z[k] for k in ["delay", *CONTROLS]})
            if log[split]["mismatches"] or log[split]["checked"] != len(a["y"]):
                raise ValueError(f"unverified {r} {split}")
            checked += len(a["y"])
            raw += log[split]["raw_windows"]
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in COLUMNS]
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
    pooled = {k: summary(a[k], y) for k in COLUMNS}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in COLUMNS]
    archive = read(ALT / "comparison.json")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[: len(KEYS)], archive["macro_f1"][key], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, [*KEYS, *CONTROLS, "delay"])
    changed = a["dual"] != a["delay"]
    fixed = int((changed & (a["delay"] == y)).sum())
    lost = int((changed & (a["dual"] == y)).sum())
    dump(
        root / "comparison.json",
        {
            "columns": COLUMNS,
            "macro_f1": rows,
            "pooled": pooled,
            "ci95": ci,
            "diagnostics": diag,
            "checked": checked,
            "raw": raw,
            "vs_dual": {"changed": int(changed.sum()), "fixed": fixed, "lost": lost},
        },
    )
    lines = [
        "# Temporal Delay Network на базе Dual + Soft",
        "",
        "Проверяем, улучшает ли явная история прогноз нагрева CPU на следующую минуту. Для каждой из пяти моделей обучены с нуля в KNP CPU глобальная ветвь и четыре бинарные группы. Основное сравнение с Dual сохраняет те же 84 источника и начальные веса на нейрон. Из них 42 связи передают текущую минуту, 21 — предыдущую и 21 — спайки трёхминутной давности.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(NAMES) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.4f}" for v in row[: len(NAMES)]) + " |"
        )
    lines += [
        "",
        f"В pooled объединены {len(y)} непересекающихся окон seed 0 из отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации f60. Тест предшествует обучению и уже использовался при сравнении архитектур.",
        "",
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global до и после повторной калибровки. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Во всех трёх случаях слой отключён после обучения. Стрелка обозначает замену памяти при прогнозе при сохранённых параметрах. Alt чередует память по эпохам.",
        "",
        "## Разность на объединённой валидации",
        "",
        "Из Macro-F1 Delay вычтен результат каждой альтернативы. Приближённые 95%-е интервалы получены парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        "| База сравнения | Δ Macro-F1 | 95% ДИ |",
        "|---|---:|---|",
    ]
    for k, label in REFERENCES.items():
        lo, hi = ci[k]
        delta = pooled["delay"]["macro_f1"] - pooled[k]["macro_f1"]
        lines.append(f"| {label} | {delta:+.4f} | от {lo:+.5f} до {hi:+.5f} |")
    lines += [
        "",
        f"Относительно Dual изменено решений — {int(changed.sum())}, исправлено ошибок — {fixed}, потеряно верных ответов — {lost}.",
        "",
    ]
    lines += class_tables(pooled, [*KEYS, "delay"], NAMES)
    lines += [
        "## Вклад задержек",
        "",
        "Каждый контроль заменяет указанные задержанные входы текущими спайками. Веса и пороги сохранены. Расчёт выполнен по спайкам памяти без повторного обучения.",
        "",
        "| Отрезок | Без 1 мин | Без 3 мин | Без обеих | Delay |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.4f}" for v in [*row[-3:], row[-4]]) + " |"
        )
    lines += [
        "",
        "## Выбор эпох и активность Delay",
        "",
        "Порядок групп в столбце эпох — Global, Heating, Strong, Low и High. Последние столбцы показывают число валидационных окон без спайков у 50 и 130 нейронов до выбора победителя.",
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
        "[Протокол и выводы](../../docs/temporal_delay.md) · [Метрики JSON](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
