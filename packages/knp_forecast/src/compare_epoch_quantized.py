"""Audit projected weights and compare the five paired Homeostatic + Global fits."""

from pathlib import Path

import numpy as np
from compare_balanced_heating import KEYS as PREV_KEYS
from compare_balanced_heating import LABELS as PREV_LABELS
from compare_balanced_heating import pair as previous_pair
from compare_competitive256 import verify_training
from compare_dual_memory import class_tables, read
from compare_tree10 import RUNS, paired_interval
from epoch_quantization import project
from evaluate_hybrid10 import dump, summary
from expansion256 import hidden_teacher
from homeostatic256 import balanced_top_two
from multitick_head import load_data
from run_epoch_quantized import BASE, MEM

PREV = Path("runs/balanced_heating_full")
REF = "homeo"
NEW = "epoch_quantized"
KEYS = [*PREV_KEYS, NEW]
LABELS = [*PREV_LABELS, "Квантование по эпохам"]


def audit_layer(out, r, layer, *, quantized=True):
    d = out / layer
    old = BASE / r / layer
    log = read(d / "training.json")
    original = read(old / "training.json")
    for k in ("fit_windows", "seed", "ticks", "fanin", "positive_counts"):
        if log[k] != original[k]:
            raise ValueError(f"{r} {layer}: mismatch in {k}")
    with np.load(d / "initial.npz") as a, np.load(old / "initial.npz") as b:
        for k in ("head_mask", "weights"):
            np.testing.assert_array_equal(a[k], b[k])
        mask, previous = a["head_mask"], a["weights"]
    if layer == "hidden":
        mem, y = load_data(MEM / out.parent.name / "ordinal", "fit")
        eligible = hidden_teacher(y)
        with np.load(old / "epoch1.npz") as a, np.load(d / "epoch1.npz") as b:
            np.testing.assert_array_equal(a["weights"], b["weights"])
    if not quantized and any(d.glob("transition*.npz")):
        raise ValueError("unexpected intermediate quantization")
    errors = []
    for epoch, row in enumerate(log["epochs"], 1):
        if layer == "hidden":
            with np.load(d / f"reward{epoch}.npz") as z:
                reward = z["reward"]
            np.testing.assert_array_equal(
                reward, balanced_top_two(mem, previous, eligible, log["seed"], epoch)
            )
            np.testing.assert_array_equal(reward.sum(0), row["reward_counts"])
        with np.load(d / f"epoch{epoch}.npz") as z:
            trained = z["weights"]
        changed = int((np.abs(previous - trained) > 1e-7).sum())
        if row["changed"] != changed or trained[~mask].any():
            raise ValueError("invalid STDP weight changes")
        if not quantized:
            if "projection_mae" in row or trained.dtype != np.float32:
                raise ValueError("expected full precision feedback")
            previous = trained
            continue
        if epoch == 5:
            break
        previous, codes, scales = project(trained, mask)
        with np.load(d / f"transition{epoch}.npz") as z:
            np.testing.assert_array_equal(z["codes"], codes)
            np.testing.assert_array_equal(z["scales"], scales)
        if abs(codes).max() > 96 or any(
            len(np.unique(abs(c[m]))) > 4 for c, m in zip(codes.T, mask.T)
        ):
            raise ValueError("codebook exceeds export limits")
        err = np.abs(previous[mask] - trained[mask])
        np.testing.assert_allclose(
            [row["projection_mae"], row["projection_max"]], [err.mean(), err.max()]
        )
        errors.append(float(err.mean()))
    return errors


def audit(out, r):
    verify_training(out, r)
    base = read(BASE / r / "model.json")
    model = read(out / "model.json")
    features = read(out / "features.json")
    for graph in [model, features]:
        if not (
            graph["audit"]["within_8bit_weights"]
            and graph["audit"]["within_4_unique_weights"]
        ):
            raise ValueError("invalid graph")
    for path in (out, BASE / r):
        meta = read(path / "model.json")
        if meta["selected_epoch"] != 1 + int(np.argmax(meta["cal_macro"])):
            raise ValueError("invalid calibration selection")
    return {
        "hidden_mae": audit_layer(out, r, "hidden"),
        "global_mae": audit_layer(out, r, "global"),
        "base_epoch": base["selected_epoch"],
        "epoch": model["selected_epoch"],
        "base_cal": max(base["cal_macro"]),
        "cal": max(model["cal_macro"]),
        "base_features": read(BASE / r / "features.json")["activity"]["val"],
        "features": features["activity"]["val"],
    }


def pair(out, r, split):
    data = previous_pair(PREV / r, r, split)
    name = f"{split}_predictions.npz"
    with np.load(BASE / r / name) as old, np.load(out / name) as new:
        for z in [old, new]:
            for key in ["timestamps", "y"]:
                np.testing.assert_array_equal(data[key], z[key])
            np.testing.assert_array_equal(z["global_wta"], z["votes"].argmax(1))
        np.testing.assert_array_equal(old["global_wta"], data[REF])
        return {k: data[k] for k in ["timestamps", "y", *PREV_KEYS]} | {
            NEW: new["global_wta"],
            "new_zero": new["zero_hidden"],
            "new_retuned": new["retuned"],
            "silent": new["votes"].sum(1) == 0,
            "base_silent": old["votes"].sum(1) == 0,
        }


def summarize(
    root,
    keys,
    archive_root,
    audit_run,
    load_pair,
    *,
    controls=("new_zero", "new_retuned"),
):
    """Use the same chronological folds and verify every archived column."""
    new = keys[-1]
    folds, rows, diag = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        out = root / r
        log = read(out / "metrics.json")
        diag[r] = audit_run(out, r)
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = load_pair(out, r, split)
            if log[split]["mismatches"] or log[split]["checked"] != len(a["y"]):
                raise ValueError("unverified split")
            checked += len(a["y"])
            raw += log[split]["raw_windows"]
            diag[r][split] = {k: int(a[k].sum()) for k in ["silent", "base_silent"]}
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in keys]
            if split == "val" and r in RUNS[:3]:
                folds.append(a)
    for split in ["val", "test"]:
        rows["f60 mean " + split] = np.mean(
            [rows[r + " " + split] for r in RUNS[2:]], 0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in folds]) for k in folds[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("validation overlap")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in [*keys, *controls]}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in keys]
    archive = read(archive_root / "comparison.json")
    if archive["columns"] != keys[:-1]:
        raise ValueError("mismatched model names")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[:-1], archive["macro_f1"][key], rtol=0, atol=1e-12
        )
    ci = paired_interval(folds, keys)
    changed = a[REF] != a[new]
    return {
        "columns": keys,
        "macro_f1": rows,
        "pooled": pooled,
        "ci95": ci,
        "diagnostics": diag,
        "checked": checked,
        "raw": raw,
        "changed": int(changed.sum()),
        "fixed": int((changed & (a[new] == y)).sum()),
        "lost": int((changed & (a[REF] == y)).sum()),
        "silent": int(a["silent"].sum()),
        "base_silent": int(a["base_silent"].sum()),
    }


def compare(root):
    result = summarize(root, KEYS, PREV, audit, pair)
    dump(root / "comparison.json", result)
    report(root, result)


def report(root, result):
    rows, diag, pooled = result["macro_f1"], result["diagnostics"], result["pooled"]
    lo, hi = result["ci95"][REF]
    lines = [
        "# Homeostatic + Global WTA с квантованием между эпохами",
        "",
        "Прогноз нагрева CPU на следующую минуту. В обеих моделях на прогнозе работают квантованные веса. В новом варианте после эпох 1–4 каждого слоя веса также квантуются, возвращаются в масштаб Resource STDP и передаются в следующую эпоху. На обучении и при расчёте наград используются одни и те же восстановленные значения.",
        "",
        "## Сравнение с исходной моделью",
        "",
        "| Macro-F1 | Исходная | Между эпохами | Разность |",
        "|---|---:|---:|---:|",
    ]
    for name in ["pooled seed0", "f60 mean val", "f60 mean test", *list(rows)[:-3]]:
        before, after = rows[name][KEYS.index(REF)], rows[name][-1]
        lines.append(f"| {name} | {before:.4f} | {after:.4f} | {after - before:+.4f} |")
    lines += [
        "",
        f"В pooled объединены {pooled[NEW]['n_samples']} непересекающихся окон seed 0. Приближённый 95%-й интервал разности Macro-F1 от {lo:+.5f} до {hi:+.5f} получен парным бутстрэпом по 60-минутным блокам внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
        f"На объединённой валидации изменился прогноз в {result['changed']} окнах. Исправлено ошибок — {result['fixed']}, потеряно верных ответов — {result['lost']}. Окон без голосов Global WTA было {result['base_silent']}, стало {result['silent']}. При равенстве всех пяти сумм выбирается класс 0.",
        "",
        "## Калибровка и активность",
        "",
        "В каждой паре слева исходная модель, справа новая. Эпоха Global выбирается по максимальной Macro-F1 на cal. Для Hidden используется пятая эпоха. В последних трёх столбцах показана активность на валидации.",
        "",
        "| Запуск | Эпоха Global | Macro-F1 cal | Активных Hidden за окно | Ни разу не сработали из 256 | Окон без голосов Global |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        old, new = d["base_features"], d["features"]
        lines.append(
            f"| {r} | {d['base_epoch']} / {d['epoch']} | {d['base_cal']:.4f} / {d['cal']:.4f} | {old['mean_active']:.2f} / {new['mean_active']:.2f} | {old['never_fired']} / {new['never_fired']} | {d['val']['base_silent']} / {d['val']['silent']} |"
        )
    lines += [
        "",
        "## Контроль скрытого слоя",
        "",
        "Macro-F1 на объединённой валидации. Для двух контрольных расчётов отключены спайки Hidden на входе уже обученной головы. Во втором случае её пороги заново выбраны на cal.",
        "",
        "| Вариант | Полная модель | Без Hidden | Без Hidden с калибровкой |",
        "|---|---:|---:|---:|",
    ]
    for label, models in [
        ("Исходная", [REF, "zero_hidden", "retuned"]),
        ("Между эпохами", [NEW, "new_zero", "new_retuned"]),
    ]:
        lines.append(
            f"| {label} | "
            + " | ".join(f"{pooled[k]['macro_f1']:.4f}" for k in models)
            + " |"
        )
    lines += [
        "",
        "## Ошибка квантования в масштабе STDP",
        "",
        "Средняя абсолютная разность между выходом KNP и восстановленными весами по существующим связям. Номер столбца указывает завершённую эпоху.",
        "",
        "| Запуск | Слой | 1 | 2 | 3 | 4 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        for layer in ["hidden", "global"]:
            lines.append(
                f"| {r} | {layer} | "
                + " | ".join(f"{v:.6f}" for v in d[layer + "_mae"])
                + " |"
            )
    lines += [
        "",
        "## Macro-F1 всех вариантов",
        "",
        "Столбец «Гомеостаз» соответствует исходной Homeostatic + Global WTA. Валидация f40, f50, f60 охватывает соответственно 60–70%, 70–80% и 80–100% обучающего ряда. Средние f60 рассчитаны по трём инициализациям на одном наборе окон. Тест предшествует обучающему периоду и уже использовался при сравнении моделей.",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines.append("")
    lines += class_tables(pooled, KEYS, LABELS)
    lines += [
        "## Проверки",
        "",
        f"Проверено {result['checked']} прогнозов KNP с повторами по seed, из них {result['raw']} от исходной телеметрии. Все прогнозы совпали с расчётом по сохранённым признакам. Проверены начальные веса, маски, награды Hidden, все 40 переходов между эпохами и ограничения графов AltAI. Физическая AltAI не использовалась.",
        "",
        "[Протокол и выводы](../../docs/epoch_quantized.md) · [Метрики и диагностика](comparison.json) · [Исходная модель](../homeostatic256_full/report.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
