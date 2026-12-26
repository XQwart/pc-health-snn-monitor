"""Recompute the original five-class experiment without its metric helpers."""

from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds, raw_splits, targets
from compare_dual_memory import read
from compare_epoch_quantized import audit_layer
from compare_hidden_quantized import KEYS, LABELS
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump
from multitick_head import load_data
from run_epoch_quantized import BASE, MEM

LATEST = Path("runs/hidden_quantized_full")
NCLASS = 5


def metrics(y, p):
    """Count support, predictions and true positives per class directly."""
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("expected aligned class vectors")
    for v in [y, p]:
        if not np.issubdtype(v.dtype, np.integer) or v.min() < 0 or v.max() >= NCLASS:
            raise ValueError("invalid class")
    classes = np.arange(NCLASS)
    actual = y[:, None] == classes
    predicted = p[:, None] == classes
    hit = (actual & predicted).sum(0)
    support = actual.sum(0)
    counts = predicted.sum(0)
    f1 = 2 * hit / np.maximum(support + counts, 1)
    return {
        "n": len(y),
        "macro_f1": float(f1.mean()),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "predicted": counts.tolist(),
        "accuracy": float(np.mean(y == p)),
        "confusion": (actual.astype(int).T @ predicted.astype(int)).tolist(),
    }


def count_differences(a, b, key):
    with np.load(a) as old, np.load(b) as new:
        if old[key].shape != new[key].shape or old[key].dtype != new[key].dtype:
            raise ValueError(f"{b}: incompatible {key}")
        return int(np.count_nonzero(old[key] != new[key]))


def verify_model(root, r, cal_labels):
    out = root / r
    ref = BASE / r
    audit = {}
    for layer in ("hidden", "global"):
        d = out / layer
        log = read(d / "training.json")
        if (
            not log["from_scratch"]
            or len(log["epochs"]) != 5
            or not all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"incomplete {layer} in {out}")
        audit_layer(out, r, layer, quantized=False)
        audit[layer] = [
            count_differences(
                ref / layer / f"epoch{i}.npz", d / f"epoch{i}.npz", "weights"
            )
            for i in range(1, 6)
        ]
    audit["reward_bits"] = [
        count_differences(
            ref / f"hidden/reward{i}.npz", out / f"hidden/reward{i}.npz", "reward"
        )
        for i in range(1, 6)
    ]
    audit["hidden_spikes"] = {
        s: count_differences(ref / f"{s}_hidden.npz", out / f"{s}_hidden.npz", "hidden")
        for s in ["fit", "cal", "val"] + (["test"] if r.startswith("f60") else [])
    }
    audit["calibrated_weights"] = [
        count_differences(ref / f"cal{i}.npz", out / f"cal{i}.npz", "weights")
        for i in range(1, 6)
    ]
    audit["thresholds"] = [
        count_differences(ref / f"cal{i}.npz", out / f"cal{i}.npz", "thresholds")
        for i in range(1, 6)
    ]
    for name, d in [("archive", ref), ("repeat", out)]:
        model = read(d / "model.json")
        for graph in [model, read(d / "features.json")]:
            if not (
                graph["audit"]["within_8bit_weights"]
                and graph["audit"]["within_4_unique_weights"]
            ):
                raise ValueError("invalid graph")
        scores = []
        for epoch in range(1, 6):
            counts = independent_votes(d, "cal", epoch, len(cal_labels))
            scores.append(metrics(cal_labels, counts.argmax(1))["macro_f1"])
        np.testing.assert_allclose(scores, model["cal_macro"], rtol=0, atol=1e-12)
        if model["selected_epoch"] != 1 + int(np.argmax(scores)):
            raise ValueError("unexpected calibration selection")
        audit[name + "_cal"] = scores
        audit[name + "_epoch"] = model["selected_epoch"]
    return audit


def independent_votes(folder, split, epoch, n):
    """Explicit integrate-and-reset simulation of the ten presentation ticks."""
    m, _ = load_data(MEM / folder.parent.name / "ordinal", split)
    with (
        np.load(folder / f"{split}_hidden.npz") as h,
        np.load(folder / f"cal{epoch}.npz") as z,
    ):
        current = np.column_stack([m[:n], h["hidden"]]).astype(np.int32) @ z["weights"]
        threshold = z["thresholds"]
    return simulate_votes(current, threshold)


def simulate_votes(current, threshold):
    n = len(current)
    charge = np.zeros_like(current)
    counts = np.zeros_like(current)
    for _ in range(10):
        charge = np.maximum(0, charge + current)
        fired = charge >= threshold
        counts += fired
        charge[fired] = 0
    return counts.reshape(n, NCLASS, 10).sum(2)


def split_check(folder, split, ts, y):
    with np.load(folder / f"{split}_predictions.npz") as z:
        np.testing.assert_array_equal(ts, z["timestamps"])
        np.testing.assert_array_equal(y, z["y"])
        pred = z["global_wta"]
        votes = z["votes"]
    epoch = read(folder / "model.json")["selected_epoch"]
    np.testing.assert_array_equal(
        votes, independent_votes(folder, split, epoch, len(y))
    )
    np.testing.assert_array_equal(pred, votes.argmax(axis=1))
    result = metrics(y, pred)
    saved = read(folder / "metrics.json")[split]
    if saved["mismatches"] or saved["checked"] != len(y):
        raise ValueError("incomplete KNP evaluation")
    result["silent"] = int((votes.sum(1) == 0).sum())
    result["raw_windows"] = saved["raw_windows"]
    result["saved_macro_f1"] = saved["global_wta"]["macro_f1"]
    np.testing.assert_array_equal(
        result["confusion"], saved["global_wta"]["confusion_matrix"]
    )
    return result, pred, votes


def period_utc(timestamps_ms):
    endpoints = timestamps_ms[[0, -1]].astype("datetime64[ms]")
    return [str(t) for t in endpoints.astype("datetime64[m]")]


def compare(root, raw):
    train, test = raw_splits(raw)
    base = read(BASE / "comparison.json")
    idx = base["columns"].index("homeo")
    checks, rows, details = {}, {}, {}
    pooled = []
    for r in RUNS:
        fold = r.split("/")[0]
        limits = bounds(fold, train.rows, test.rows)
        start, stop = limits["cal"]
        checks[r] = verify_model(
            root, r, targets(train.values[start:stop], train.metrics)
        )
        inputs = read(root / fold / "input_check.json")
        if inputs["windows"] != {k: b - a - 1 for k, (a, b) in limits.items()}:
            raise ValueError("memory coverage mismatch")
        for split in ["val", "test"] if fold == "f60" else ["val"]:
            i, j = limits[split]
            data = test if split == "test" else train
            ts = data.timestamps[i : j - 1]
            y = targets(data.values[i:j], data.metrics)
            old, p, v = split_check(BASE / r, split, ts, y)
            new, q, w = split_check(root / r, split, ts, y)
            if new["raw_windows"] != len(y):
                raise ValueError("full KNP parity from raw telemetry required")
            key = r + " " + split
            details[key] = {
                "archive": old,
                "repeat": new,
                "changed": int((p != q).sum()),
                "vote_windows": int((v != w).any(axis=1).sum()),
            }
            rows[key] = [base["macro_f1"][key][idx], old["macro_f1"], new["macro_f1"]]
            if split == "val" and r in RUNS[:3]:
                pooled.append(np.column_stack([ts, y, p, q]))
    for split in ("val", "test"):
        k = "f60 mean " + split
        rows[k] = [
            base["macro_f1"][k][idx],
            *np.mean([rows[r + " " + split][1:] for r in RUNS[2:]], axis=0).tolist(),
        ]
    ts, y, p, q = np.vstack(pooled).T
    if not np.all(np.diff(ts) > 0):
        raise ValueError("overlapping validation windows")
    combined = {"archive": metrics(y, p), "repeat": metrics(y, q)}
    rows["pooled seed0"] = [
        base["macro_f1"]["pooled seed0"][idx],
        combined["archive"]["macro_f1"],
        combined["repeat"]["macro_f1"],
    ]
    history = read(LATEST / "comparison.json")
    if history["columns"] != KEYS:
        raise ValueError("unexpected historical models")
    for key, row in rows.items():
        np.testing.assert_allclose(
            row[0], history["macro_f1"][key][KEYS.index("homeo")], rtol=0, atol=1e-12
        )
    result = {
        "macro_f1": rows,
        "pooled": combined,
        "training": checks,
        "splits": details,
        "max_archive_error": max(abs(a - b) for a, b, _ in rows.values()),
        "max_repeat_error": max(abs(a - c) for a, _, c in rows.values()),
        "checked": sum(d["repeat"]["raw_windows"] for d in details.values()),
        "archive_raw": sum(d["archive"]["raw_windows"] for d in details.values()),
        "changed": sum(d["changed"] for d in details.values()),
        "vote_windows": sum(d["vote_windows"] for d in details.values()),
        "periods_utc": {s.name: period_utc(s.timestamps) for s in (train, test)},
    }
    dump(root / "comparison.json", result)
    report(root, result, history)


def report(root, result, history):
    rows = result["macro_f1"]
    details = result["splits"]
    lines = [
        "# Повторное обучение Homeostatic + Global WTA",
        "",
        "Проверка прогноза нагрева CPU на следующую минуту. Для каждой инициализации заново обучены Hidden и Global в KNP CPU без промежуточного округления. Метки рассчитаны заново по температуре 32 ядер. F1 пересчитан по числу правильных ответов, фактических событий и прогнозов каждого класса.",
        "",
        "## Сверка Macro-F1",
        "",
        "В первом столбце с результатами приведено значение из исходного JSON. Второй получен из архивных прогнозов с заново вычисленными метками. Третий рассчитан тем же способом после повторного обучения.",
        "",
        "| Отрезок | Опубликовано | Пересчёт архива | Новое обучение | Δ к публикации |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ["f60 mean test", "pooled seed0", "f60 mean val", *details]:
        a, b, c = rows[key]
        lines.append(f"| {key} | {a:.8f} | {b:.8f} | {c:.8f} | {c - a:+.8f} |")
    lines += [
        "",
        f"Максимальная абсолютная разность с опубликованными значениями при пересчёте архива равна {result['max_archive_error']:.3g}, после повторного обучения — {result['max_repeat_error']:.3g}.",
        "",
        "Средний тест — среднее трёх значений Macro-F1 на одних и тех же 4 531 окнах. Общая валидация объединяет 6 682 непересекающихся окна seed 0. Строка f60 mean val усредняет результаты трёх инициализаций на последнем отрезке.",
        "",
        "## F1 каждого класса в повторном запуске",
        "",
        "| Отрезок | <0,5 °C | 0,5–1,5 °C | 1,5–3 °C | 3–6 °C | ≥6 °C | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    measured = {k: d["repeat"] for k, d in details.items()}
    measured["pooled seed0"] = result["pooled"]["repeat"]
    for k, d in measured.items():
        lines.append(
            f"| {k} | "
            + " | ".join(f"{v:.4f}" for v in [*d["f1"], d["accuracy"]])
            + " |"
        )
    lines += [
        "",
        "## Состав выборок",
        "",
        "| Выборка | Всего | Класс 0 | Класс 1 | Класс 2 | Класс 3 | Класс 4 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in [("Тест", "f60/seed0 test"), ("Общая валидация", "pooled seed0")]:
        d = measured[key]
        lines.append(
            f"| {name} | {d['n']} | " + " | ".join(map(str, d["support"])) + " |"
        )
    lines += [
        "",
        "## Сверка обучения",
        "",
        "В столбцах весов указано число различных значений по всем пяти сохранённым эпохам. Для Hidden также проверены получатели награды и спайки на всех использованных разбиениях. Последняя пара чисел показывает выбранную на cal эпоху Global в архиве и повторе.",
        "",
        "| Запуск | Веса Hidden | Маски наград | Спайки Hidden | Веса Global | Веса после квантования Global | Пороги Global | Эпоха |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r, d in result["training"].items():
        lines.append(
            f"| {r} | {sum(d['hidden'])} | {sum(d['reward_bits'])} | {sum(d['hidden_spikes'].values())} | {sum(d['global'])} | {sum(d['calibrated_weights'])} | {sum(d['thresholds'])} | {d['archive_epoch']} / {d['repeat_epoch']} |"
        )
    lines += [
        "",
        "## Проверка прогнозов",
        "",
        "| Отрезок | Окон | Различий в голосах | Различий в классе | Без голосов | Из телеметрии в архиве | Из телеметрии в повторе |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in details.items():
        a, b = d["archive"], d["repeat"]
        lines.append(
            f"| {k} | {b['n']} | {d['vote_windows']} | {d['changed']} | {b['silent']} | {a['raw_windows']} | {b['raw_windows']} |"
        )
    lines += [
        "",
        f"От исходной телеметрии проверено {result['checked']} прогнозов с повторами по seed. В исходном запуске эта проверка охватывала {result['archive_raw']} прогнозов. Метрики обоих запусков рассчитаны на всех окнах. Различий между запусками по голосам — {result['vote_windows']}, по итоговому классу — {result['changed']}. При равенстве всех пяти сумм голосов побеждает класс 0.",
        "",
        "## Матрица ошибок на общей валидации",
        "",
        "Строки обозначают истинный класс, столбцы — прогноз. Классы 0–4 идут по возрастанию нагрева.",
        "",
        "| Класс | 0 | 1 | 2 | 3 | 4 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, counts in enumerate(measured["pooled seed0"]["confusion"]):
        lines.append(f"| {i} | " + " | ".join(map(str, counts)) + " |")
    lines += [
        "",
        "## Сравнение с предыдущими экспериментами",
        "",
        "Исторические значения взяты из отчёта о квантовании Hidden. «Гомеостаз» соответствует исходной Homeostatic + Global WTA. Повтор использует ту же архитектуру.",
        "",
        "| Модель | Общая валидация | f60 mean val | f60 mean test |",
        "|---|---:|---:|---:|",
    ]
    cols = ["pooled seed0", "f60 mean val", "f60 mean test"]
    for i, label in enumerate(LABELS):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{history['macro_f1'][k][i]:.4f}" for k in cols)
            + " |"
        )
    lines.append("| Повтор | " + " | ".join(f"{rows[k][-1]:.4f}" for k in cols) + " |")
    lines += [
        "",
        "Тест предшествует обучающему периоду и использовался при сравнении архитектур. Повтор проверяет воспроизводимость результата на этих данных. Для оценки на будущем периоде нужен новый отрезок.",
        "",
        "[Протокол и выводы](../../docs/homeostatic_repeat.md) · [Метрики и матрицы ошибок](comparison.json) · [Архив](../homeostatic256_full/report.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
