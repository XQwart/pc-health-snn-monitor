"""Paired evaluation of the exported no-Hidden leader and its Low calibration."""

from collections import Counter
from pathlib import Path

import numpy as np
from compare_alternating_memory import KEYS, paired
from compare_dual_memory import class_tables, read
from compare_temporal_delay import ALT, NAMES
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from soft10 import scores
from train_tree10 import NODES

DELAY = Path("runs/temporal_delay_full")
COLUMNS = [*KEYS, "delay", "selective"]
TITLES = [*NAMES, "Low"]
REF = "soft_retuned"


def load_pair(root, r, split):
    data = paired(ALT / r, r, split)
    file = f"{split}_predictions.npz"
    with (
        np.load(DELAY / r / file) as z,
        np.load(root / "baseline" / r / file) as base,
        np.load(root / "selected" / r / file) as selected,
    ):
        for result in (z, base, selected):
            for key in ("timestamps", "y"):
                np.testing.assert_array_equal(result[key], data[key])
        np.testing.assert_array_equal(base["pred"], data[REF])
        np.testing.assert_array_equal(base["votes"], selected["votes"])
        np.testing.assert_array_equal(
            base["bits"][:, [0, 1, 3]], selected["bits"][:, [0, 1, 3]]
        )
        data.update(
            delay=z["delay"],
            selective=selected["pred"],
            low_changed=base["bits"][:, 2] != selected["bits"][:, 2],
        )
    return data


def sensitivity(root):
    """Change one bit at a time, keeping the original WTA votes fixed."""
    stats = {
        k: {"changed": 0, "lost": 0, "fixed_by_class": np.zeros(5, int)} for k in NODES
    }
    for r in RUNS[:3]:
        out = root / "baseline" / r
        with (
            np.load(out / "parameters.npz") as p,
            np.load(out / "val_predictions.npz") as z,
        ):
            gains, v, bits, y, base = (
                p["gains"],
                z["votes"],
                z["bits"],
                z["y"],
                z["pred"],
            )
        for j, k in enumerate(NODES):
            trial = bits.copy()
            trial[:, j] = ~trial[:, j]
            alt = scores(v, trial, gains).argmax(1)
            changed = alt != base
            stats[k]["changed"] += int(changed.sum())
            stats[k]["lost"] += int((changed & (base == y)).sum())
            stats[k]["fixed_by_class"] += np.bincount(
                y[changed & (alt == y)], minlength=5
            )
    for row in stats.values():
        row["fixed_by_class"] = row["fixed_by_class"].tolist()
    return stats


def compare(root):
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        path = root / "selected" / r
        cal = read(path / "calibration.json")
        diag[r] = {
            "before": cal["before"],
            "after": cal["after"],
            "cal_base": cal["base"]["macro_f1"],
            "cal_selected": cal["selected"]["macro_f1"],
            "admissible": cal["admissible"],
            "candidates": len(cal["grid"][0]) * len(cal["grid"][1]),
        }
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = load_pair(root, r, split)
            for variant in ("baseline", "selected"):
                log = read(root / variant / r / "metrics.json")[split]
                if log["mismatches"] or log["checked"] != len(a["y"]):
                    raise ValueError(f"unverified {r} {variant} {split}")
                checked += log["checked"]
                raw += log["raw_windows"]
                diag[r][variant + "_" + split + "_silent"] = log["silent"]
            diag[r][split + "_changed"] = int((a["selective"] != a[REF]).sum())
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
    archive = read(DELAY / "comparison.json")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[:-1], archive["macro_f1"][key][:-3], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, COLUMNS)
    changed = a[REF] != a["selective"]
    fixed = int((changed & (a["selective"] == y)).sum())
    lost = int((changed & (a[REF] == y)).sum())
    changes = [
        {
            "timestamp_ms": int(a["timestamps"][i]),
            "actual": int(y[i]),
            "before": int(a[REF][i]),
            "after": int(a["selective"][i]),
        }
        for i in np.flatnonzero(changed)
    ]
    effect = sensitivity(root)
    dump(
        root / "comparison.json",
        {
            "columns": COLUMNS,
            "sensitivity": effect,
            "macro_f1": rows,
            "pooled": pooled,
            "ci95": ci,
            "diagnostics": diag,
            "checked": checked,
            "raw": raw,
            "low_changed": int(a["low_changed"].sum()),
            "changes": changes,
            "fixed": fixed,
            "lost": lost,
        },
    )
    lo, hi = ci[REF]
    delta = pooled["selective"]["macro_f1"] - pooled[REF]["macro_f1"]
    lines = [
        "# Selective Readout Calibration для группы Low",
        "",
        "Проверяем, можно ли улучшить прогноз нагрева CPU на следующей минуте, изменив два порога группы Low у лидера объединённой валидации. Модель «Без Hidden²» воспроизведена отдельным графом KNP. Обе версии используют одну и ту же память и одни и те же обученные веса.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(TITLES) + " |",
        "|---|" + "---:|" * len(COLUMNS),
    ]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"В pooled объединены {len(y)} непересекающихся окон seed 0 из отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации f60. Тест предшествует обучению и уже использовался при сравнении архитектур.",
        "",
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global до и после повторной калибровки. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Стрелка обозначает замену памяти при прогнозе при сохранённых параметрах. Alt чередует память по эпохам. Delay использует задержки на одну и три минуты.",
        "",
        "## Изменение относительно «Без Hidden²»",
        "",
        f"Разность Macro-F1 на объединённой валидации составила {delta:+.5f}. Приближённый 95%-й интервал от {lo:+.5f} до {hi:+.5f} получен парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        f"Изменений выхода группы Low — {int(a['low_changed'].sum())}, итогового класса — {len(changes)}. Исправлено ошибок — {fixed}, потеряно верных ответов — {lost}. Остальные изменения произошли между ошибочными классами.",
        "",
        "| Запуск | Пороги до | После | Допустимо / всего | Macro-F1 cal до | После | Изменено на val | Молчит голова на val до / после |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        lines.append(
            f"| {r} | {d['before']} | {d['after']} | {d['admissible']} / {d['candidates']} | {d['cal_base']:.4f} | {d['cal_selected']:.4f} | {d['val_changed']} | {d['baseline_val_silent']} / {d['selected_val_silent']} |"
        )
    lines += [
        "",
        "## Какие классы изменились на валидации",
        "",
        "Классы 0–4 идут по возрастанию нагрева. Указано число окон для каждого перехода.",
        "",
        "| Истинный класс | До | После | Окон |",
        "|---:|---:|---:|---:|",
    ]
    counts = Counter((d["actual"], d["before"], d["after"]) for d in changes)
    for (truth, old, new), n in sorted(counts.items()):
        lines.append(f"| {truth} | {old} | {new} | {n} |")
    lines += [
        "",
        "## Влияние бинарных групп исходного графа",
        "",
        "Для каждого окна по очереди инвертировали один бинарный ответ, оставив голоса Global и три других ответа прежними. Столбцы 0–4 показывают, сколько ошибок исправила инверсия для каждого истинного класса. Это диагностика чувствительности на валидации. Она не использовалась для подбора порогов.",
        "",
        "| Группа | Изменён класс | Потеряно верных | 0 | 1 | 2 | 3 | 4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, item in effect.items():
        lines.append(
            f"| {k} | {item['changed']} | {item['lost']} | "
            + " | ".join(map(str, item["fixed_by_class"]))
            + " |"
        )
    lines.append("")
    lines += class_tables(pooled, COLUMNS, TITLES)
    lines += [
        "## Проверка и воспроизведение",
        "",
        f"Проверено {checked} прогнозов с учётом повторов по seed и двух графов. Из них от исходной телеметрии — {raw}. Все решения KNP совпали с расчётом по сохранённым признакам. Все ответы исходного графа совпали с архивным контролем.",
        "",
        "[Протокол и выводы](../../docs/selective_low.md) · [Метрики и изменённые прогнозы](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
