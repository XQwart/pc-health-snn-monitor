"""Paired evaluation of the Heating calibration and its no-hidden baseline."""

from pathlib import Path

import numpy as np
from compare_dual_memory import class_tables, read
from compare_selective_low import COLUMNS, REF, TITLES, load_pair
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from run_selective_heating import BASE, parameters, verify_fixed

LOW = Path("runs/selective_low_full")
KEYS = [*COLUMNS, "heating"]
LABELS = [*TITLES, "Heating"]


def pair(out, r, split):
    data = load_pair(LOW, r, split)
    file = f"{split}_predictions.npz"
    with np.load(BASE / r / file) as old, np.load(out / file) as new:
        for k in ("timestamps", "y"):
            np.testing.assert_array_equal(data[k], new[k])
        np.testing.assert_array_equal(old["votes"], new["votes"])
        np.testing.assert_array_equal(old["bits"][:, 1:], new["bits"][:, 1:])
        data.update(
            heating=new["pred"], bit_changed=old["bits"][:, 0] != new["bits"][:, 0]
        )
    return data


def compare(root):
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        out = root / r
        verify_fixed(parameters(BASE / r), parameters(out))
        log = read(out / "metrics.json")
        cal = read(out / "calibration.json")
        diag[r] = {
            k: cal[k]
            for k in (
                "before",
                "after",
                "candidates",
                "admissible",
                "blocks_before",
                "blocks_after",
            )
        }
        diag[r].update(
            cal_base=cal["base"]["macro_f1"],
            cal_selected=cal["selected"]["macro_f1"],
            silent=log["val"]["silent"],
            base_silent=read(BASE / r / "metrics.json")["val"]["silent"],
        )
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = pair(out, r, split)
            if log[split]["mismatches"] or log[split]["checked"] != len(a["y"]):
                raise ValueError(f"unverified {r} {split}")
            checked += len(a["y"])
            raw += log[split]["raw_windows"]
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in KEYS]
            diag[r][split + "_changed"] = int((a["heating"] != a[REF]).sum())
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
    archive = read(LOW / "comparison.json")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[:-1], archive["macro_f1"][key], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, KEYS)
    changed = a[REF] != a["heating"]
    fixed = int((changed & (a["heating"] == y)).sum())
    lost = int((changed & (a[REF] == y)).sum())
    changes = [
        {
            "timestamp_ms": int(a["timestamps"][i]),
            "actual": int(y[i]),
            "before": int(a[REF][i]),
            "after": int(a["heating"][i]),
        }
        for i in np.flatnonzero(changed)
    ]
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
            "bit_changed": int(a["bit_changed"].sum()),
            "changes": changes,
            "fixed": fixed,
            "lost": lost,
        },
    )
    lo, hi = ci[REF]
    delta = pooled["heating"]["macro_f1"] - pooled[REF]["macro_f1"]
    lines = [
        "# Selective Heating Calibration",
        "",
        "Задача — прогноз класса нагрева CPU на следующей минуте. У лидера «Без Hidden²» меняются только два порога нейронов Heating и граница разности голосов этой группы. Все веса, остальные группы и коэффициенты объединения сохранены.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"В pooled объединены {len(y)} непересекающихся окон seed 0 из отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации f60. Тест предшествует обучению и уже использовался при сравнении архитектур.",
        "",
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global до и после повторной калибровки. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Стрелка обозначает замену памяти при прогнозе при сохранённых параметрах. Alt чередует память по эпохам. Delay использует задержки на одну и три минуты. Low и Heating настроены по отдельности от одной исходной модели.",
        "",
        "## Изменение относительно «Без Hidden²»",
        "",
        f"Разность Macro-F1 на объединённой валидации составила {delta:+.5f}. Приближённый 95%-й интервал от {lo:+.5f} до {hi:+.5f} получен парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        f"Изменений выхода группы Heating — {int(a['bit_changed'].sum())}, итогового класса — {len(changes)}. Исправлено ошибок — {fixed}, потеряно верных ответов — {lost}.",
        "",
        "## Калибровка и перенос",
        "",
        "В тройке указаны пороги двух десяток нейронов и граница разности голосов. В последнем столбце показано, как изменилась Macro-F1 на валидации.",
        "",
        "| Запуск | До | После | Допустимо / всего | Macro-F1 cal до | После | Δ val |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        row = rows[r + " val"]
        lines.append(
            f"| {r} | {d['before']} | {d['after']} | {d['admissible']} / {d['candidates']} | {d['cal_base']:.4f} | {d['cal_selected']:.4f} | {row[-1] - row[KEYS.index(REF)]:+.4f} |"
        )
    lines += [
        "",
        "Изменение Macro-F1 в четырёх последовательных блоках cal и активность на валидации. Молчанием считается окно без спайков всех 130 нейронов до выбора победителя.",
        "",
        "| Запуск | Блок 1 | Блок 2 | Блок 3 | Блок 4 | Изменено на val | Молчание до / после |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        diffs = np.subtract(d["blocks_after"], d["blocks_before"])
        lines.append(
            f"| {r} | "
            + " | ".join(f"{v:+.4f}" for v in diffs)
            + f" | {d['val_changed']} | {d['base_silent']} / {d['silent']} |"
        )
    lines += [
        "",
        "## Граница между отсутствием и наличием нагрева",
        "",
        "| Модель | Верно выявлено ≥0,5 °C | Ложные тревоги | Пропуски | Класс 1 распознан точно | Класс 1 принят за 0 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in [REF, "heating"]:
        cm = np.array(pooled[key]["confusion_matrix"])
        lines.append(
            f"| {LABELS[KEYS.index(key)]} | {cm[1:, 1:].sum()} | {cm[0, 1:].sum()} | {cm[1:, 0].sum()} | {cm[1, 1]} | {cm[1, 0]} |"
        )
    lines.append("")
    lines += class_tables(pooled, KEYS, LABELS)
    lines += [
        "## Проверка и воспроизведение",
        "",
        f"Проверено {checked} прогнозов с учётом повторов по seed. Из них от исходной телеметрии — {raw}. Все решения KNP совпали с расчётом по сохранённым признакам. Голоса Global и решения Strong, Low и High совпали с архивной моделью.",
        "",
        "[Протокол и выводы](../../docs/selective_heating.md) · [Метрики и изменённые прогнозы](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
