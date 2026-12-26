"""Compare class-balanced Heating replay to the frozen no-Hidden leader."""

from pathlib import Path

import numpy as np
from balanced_heating import ARCHIVE, MEM
from compare_dual_memory import class_tables, read
from compare_selective_heating import KEYS as PREVIOUS_KEYS
from compare_selective_heating import LABELS as PREVIOUS_LABELS
from compare_selective_heating import REF
from compare_selective_heating import pair as previous_pair
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_multitick import spike_counts
from multitick_head import load_data
from run_balanced_heating import validate_fit, verify_fixed
from run_selective_heating import BASE, parameters
from run_soft_joint import quantized
from train_hybrid10 import TICKS

PREVIOUS = Path("runs/selective_heating_full")
KEYS = [*PREVIOUS_KEYS, "balanced"]
LABELS = [*PREVIOUS_LABELS, "Balanced"]


def pair(out, r, split):
    data = previous_pair(PREVIOUS / r, r, split)
    file = f"{split}_predictions.npz"
    with np.load(BASE / r / file) as old, np.load(out / file) as new:
        for k in ("timestamps", "y"):
            np.testing.assert_array_equal(data[k], new[k])
        np.testing.assert_array_equal(old["votes"], new["votes"])
        np.testing.assert_array_equal(old["bits"][:, 1:], new["bits"][:, 1:])
        data.update(
            balanced=new["pred"], bit_changed=old["bits"][:, 0] != new["bits"][:, 0]
        )
    return data


def activity(out, r, stats):
    """Count windows with at least one spike in each binary subpopulation."""
    src = (MEM / r).parent / "ordinal"
    x, y = load_data(src, "val")
    n = temporal_stop(src)
    x = x[:n].astype(np.int32)
    result = {}
    for name, folder in [("baseline", BASE / r), ("balanced", out)]:
        _, _, b, u, cuts, _ = parameters(folder)
        counts = spike_counts(x @ b[:, :20], u[:20], TICKS)
        votes = counts.reshape(n, 2, 10).sum(2)
        positive = votes[:, 1] - votes[:, 0] >= cuts[0]
        with np.load(folder / "val_predictions.npz") as pred:
            np.testing.assert_array_equal(pred["y"], y[:n])
            np.testing.assert_array_equal(positive, pred["bits"][:, 0])
        if positive.sum() != stats[name]["positive"]:
            raise ValueError(f"{r}: inconsistent Heating votes")
        result[name] = (votes > 0).sum(axis=0).tolist()
    return result


def compare(root):
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        out = root / r
        params = parameters(out)
        verify_fixed(parameters(BASE / r), params)
        log = read(out / "metrics.json")
        diag[r] = read(out / "balance.json")
        for key, value in validate_fit(root, r).items():
            if diag[r][key] != value:
                raise ValueError(f"{r}: stale diagnostics for {key}")
        epoch = read(ARCHIVE / r / "model.json")["nodes"]["heating"]["epoch"]
        if diag[r]["epoch"] != epoch:
            raise ValueError(f"{r}: Heating checkpoint changed")
        np.testing.assert_array_equal(
            params[2][:, :20], quantized(out / "heating", epoch)[:336]
        )
        diag[r].update(
            heating_thresholds=params[3][:20:10].tolist(),
            heating_cut=int(params[4][0]),
            active_windows=activity(out, r, diag[r]["val"]),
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
            diag[r][split + "_changed"] = int((a["balanced"] != a[REF]).sum())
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
    archive = read(PREVIOUS / "comparison.json")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[:-1], archive["macro_f1"][key], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, KEYS)
    changed = a[REF] != a["balanced"]
    fixed = int((changed & (a["balanced"] == y)).sum())
    lost = int((changed & (a[REF] == y)).sum())
    changes = [
        {
            "timestamp_ms": int(a["timestamps"][i]),
            "actual": int(y[i]),
            "before": int(a[REF][i]),
            "after": int(a["balanced"][i]),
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
    delta = pooled["balanced"]["macro_f1"] - pooled[REF]["macro_f1"]
    lines = [
        "# Class-Balanced STDP для группы Heating",
        "",
        f"На объединённой валидации Macro-F1 исходной модели «Без Hidden²» равна {pooled[REF]['macro_f1']:.4f}, после балансировки — {pooled['balanced']['macro_f1']:.4f}. По сравнению с исходной моделью изменены веса только 20 нейронов Heating. Эпоха, пороги и остальные группы сохранены.",
        "",
        "| Macro-F1 | Без Hidden² | Balanced | Разность |",
        "|---|---:|---:|---:|",
    ]
    for name in ("pooled seed0", "f60 mean val", "f60 mean test"):
        before, after = rows[name][KEYS.index(REF)], rows[name][-1]
        lines.append(f"| {name} | {before:.4f} | {after:.4f} | {after - before:+.4f} |")
    lines += [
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
        "Без Hidden и Без Hidden¹ относятся к Гомеостазу с Global до и после повторной калибровки. Без Hidden² относится к Hidden + Soft с повторной калибровкой. Стрелка обозначает замену памяти при прогнозе при сохранённых параметрах. Alt чередует память по эпохам. Delay использует задержки на одну и три минуты. Low и Heating настроены по отдельности от одной исходной модели. Balanced обучает Heating заново на примерах с долей нагрева 50% без повторной калибровки.",
        "",
        "## Изменение относительно «Без Hidden²»",
        "",
        f"Разность Macro-F1 на объединённой валидации составила {delta:+.5f}. Приближённый 95%-й интервал от {lo:+.5f} до {hi:+.5f} получен парным бутстрэпом по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        f"Изменений выхода группы Heating — {int(a['bit_changed'].sum())}, итогового класса — {len(changes)}. Исправлено ошибок — {fixed}, потеряно верных ответов — {lost}.",
        "",
        "## Обучение Resource STDP",
        "",
        "Числа в столбцах с нагревом относятся к одной эпохе. За пять эпох выборка охватывает все исходные окна. В последнем столбце указано число изменившихся весов после квантования и отключения Hidden.",
        "",
        "| Запуск | Окон fit | ≥0,5 °C до | ≥0,5 °C после | Уникальных за эпоху | За 5 эпох | Эпоха модели | Изменено весов |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        lines.append(
            f"| {r} | {d['fit']} | {d['positive']} | {d['sampled_positive']} | {d['unique_per_epoch'][0]} | {d['unique_total']} | {d['epoch']} | {d['changed_weights']} |"
        )
    lines += [
        "",
        "## Разделение классов в группе Heating",
        "",
        "В каждой паре слева исходная модель, справа Balanced. Average precision (AP) измеряет качество ранжирования по разности голосов до бинарного порога. Равные значения обрабатываются вместе. Положительные ответы подсчитаны после порога Heating, до объединения с остальными группами.",
        "",
        "| Запуск | AP cal | AP val | Положительных на val | Изменено итоговых классов на val | Окон без спайков головы на val |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        c, v = d["cal"], d["val"]
        lines.append(
            f"| {r} | {c['baseline']['ap']:.4f} / {c['balanced']['ap']:.4f} | {v['baseline']['ap']:.4f} / {v['balanced']['ap']:.4f} | {v['baseline']['positive']} / {v['balanced']['positive']} | {d['val_changed']} | {d['base_silent']} / {d['silent']} |"
        )
    lines += [
        "",
        "Число окон валидации хотя бы с одним спайком соответствующей десятки нейронов Heating. Группы могут быть активны одновременно. Для каждого запуска указаны два порога нейронов и минимальная разность голосов. Они одинаковы до и после балансировки.",
        "",
        "| Запуск | Пороги | Разность | <0,5 °C до | После | ≥0,5 °C до | После |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        a0, a1 = d["active_windows"]["baseline"]
        b0, b1 = d["active_windows"]["balanced"]
        lines.append(
            f"| {r} | {d['heating_thresholds']} | {d['heating_cut']} | {a0} | {b0} | {a1} | {b1} |"
        )
    lines += [
        "",
        "## Граница между отсутствием и наличием нагрева",
        "",
        "| Модель | Верно выявлено ≥0,5 °C | Ложные тревоги | Пропуски | Класс 1 распознан точно | Класс 1 принят за 0 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in [REF, "balanced"]:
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
        "[Протокол и выводы](../../docs/balanced_heating.md) · [Метрики и изменённые прогнозы](comparison.json)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
