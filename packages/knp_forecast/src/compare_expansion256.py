"""Paired predictions, feature diagnostics and controls with hidden spikes removed."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from hidden256 import diversity
from multitick_head import load_data
from train_tree10 import NODES

NAMES = [
    "ordinal",
    "wta",
    "hybrid",
    "tree",
    "soft",
    "onoff",
    "zero_hidden",
    "retuned",
    "expanded",
]


def read(path):
    return json.loads(path.read_text())


def load_run(root, run, split):
    d = root / run
    filename = f"{split}_predictions.npz"
    with np.load(d / filename) as data:
        a = dict(data)
    for base, names in [("soft10_full", NAMES[:5]), ("onoff8_full", ["onoff"])]:
        with np.load(Path("runs") / base / run / filename) as z:
            for k in ("timestamps", "y"):
                np.testing.assert_array_equal(a[k], z[k])
            for k in names:
                a[k] = z[k]
    with np.load(d / f"{split}_hidden.npz") as z:
        a["active"] = z["hidden"].sum(1)
    silent = a["active"] == 0
    np.testing.assert_array_equal(a["zero_hidden"][silent], a["expanded"][silent])
    return a


def verify_fit(d, run):
    if read(d / "features.json")["mismatches"]:
        raise ValueError("hidden mismatch")
    for name in ("hidden", *NODES):
        path = d / name
        info = read(path / "training.json")
        if (
            not info["from_scratch"]
            or len(info["epochs"]) != 5
            or not all(
                e["matched_relays"] and e["final_teacher_reset"] for e in info["epochs"]
            )
        ):
            raise ValueError(f"invalid native training in {path}")
        with np.load(path / "initial.npz") as z:
            weights = z["weights"]
            mask = z["head_mask"]
        if name != "hidden":
            with np.load(Path("runs/tree10_full") / run / name / "initial.npz") as z:
                np.testing.assert_array_equal(weights[:336], z["weights"])
                np.testing.assert_array_equal(mask[:336], z["head_mask"])
            np.testing.assert_array_equal(mask[336:].sum(0), np.full(20, 32))
        with np.load(path / "epoch5.npz") as z:
            diff = np.abs(z["weights"] - weights) > 1e-7
        if (
            diff[~mask].any()
            or not diff.any(0).all()
            or (name != "hidden" and not diff[336:].any(0).all())
        ):
            raise ValueError(f"missing or invalid weight updates in {path}")


def impact(a, baseline):
    old, new, y = a[baseline], a["expanded"], a["y"]
    info = {
        "changed": int((old != new).sum()),
        "corrected": int(((old != y) & (new == y)).sum()),
        "lost_correct": int(((old == y) & (new != y)).sum()),
    }
    for k in [3, 4]:
        positive = y >= k
        info[str(k)] = {
            "recovered": int((positive & (old < k) & (new >= k)).sum()),
            "missed": int((positive & (old >= k) & (new < k)).sum()),
        }
    return info


def compare(root):
    rows = {}
    samples = []
    features = {}
    total = raw = 0
    for run in RUNS:
        d = root / run
        verify_fit(d, run)
        features[run] = read(d / "features.json")["activity"]
        mem, _ = load_data(
            Path("runs/hybrid10_full") / d.parent.name / "ordinal", "val"
        )
        v = features[run]["val"]
        v["memory_dimension"] = diversity(mem[: v["windows"]])["effective_dimension"]
        report = read(d / "metrics.json")
        for split in ["val", "test"] if run.startswith("f60") else ["val"]:
            a = load_run(root, run, split)
            if report[split]["checked"] != len(a["y"]) or report[split]["mismatches"]:
                raise ValueError("native check failed")
            total += len(a["y"])
            raw += report[split]["raw_windows"]
            if split == "val" and run in RUNS[:3]:
                samples.append(a)
            rows[f"{run} {split}"] = [summary(a[k], a["y"])["macro_f1"] for k in NAMES]
    for split in ["val", "test"]:
        rows[f"f60 mean {split}"] = np.mean(
            [rows[f"{run} {split}"] for run in RUNS[2:]], 0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlap")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in NAMES}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in NAMES]
    ci = paired_interval(samples, NAMES)
    changes = {k: impact(a, k) for k in ("tree", "zero_hidden", "retuned")}
    silent = a["active"] == 0
    activity = {
        "all_silent": int(silent.sum()),
        "silent_ge3": int((silent & (y >= 3)).sum()),
        "silent_ge6": int((silent & (y == 4)).sum()),
        "mean_active": float(a["active"].mean()),
    }
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "rows": rows,
            "pooled": pooled,
            "ci95": ci,
            "changes": changes,
            "activity": activity,
            "features": features,
            "checked": total,
            "raw_windows": raw,
        },
    )
    lines = [
        "# Spiking Feature Expansion + Hierarchical WTA",
        "",
        "Прогноз класса нагрева CPU на минуту вперёд. Входные данные и фиксированная память из 336 AltAILIF совпадают с предыдущими экспериментами. Скрытый слой и все четыре узла дерева обучены с нуля по пять эпох Resource STDP в KNP CPU. PyTorch не используется.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Дерево | Soft | ON/OFF | Без Hidden | Без Hidden¹ | С Hidden |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append("| " + name + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        "«Дерево» обучено отдельно на одной памяти. В двух контрольных расчётах «Без Hidden» занулены спайки скрытого слоя новой модели. В первом сохранены пороги, во втором (¹) пороги разности голосов заново настроены по cal. Веса в обоих контролях остаются прежними.",
        "",
        f"Для pooled объединены прогнозы на {len(y)} окнах seed 0 с непересекающихся отрезков 60–70%, 70–80% и 80–100%. Первые 40%, 50% или 60% ряда использованы для обучения, следующие 20% для калибровки. Строки mean показывают среднее трёх инициализаций на одних окнах. Внешний test предшествует обучению. Отрезки уже использовались при сравнении архитектур.",
        "",
        "## Нагрев на объединённых окнах",
        "",
        "| Модель | ≥3 °C верно / ложно / пропущено | ≥6 °C верно / ложно / пропущено |",
        "|---|---|---|",
    ]
    for name, m in pooled.items():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                " / ".join(str(m[k][v]) for v in ["tp", "fp", "fn"]) for k in ["3", "4"]
            )
            + " |"
        )
    lines += [
        "",
        "## Куда попали скачки от 6 °C",
        "",
        "Строки показывают предсказанные классы для одних и тех же истинных событий класса 4. Класс 0 означает, что первый узел дерева отсёк событие.",
        "",
        "| Модель | <0,5 °C | 0,5–1,5 °C | 1,5–3 °C | 3–6 °C | ≥6 °C |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("tree", "expanded", "zero_hidden", "retuned"):
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join(map(str, pooled[k]["confusion_matrix"][4]))
            + " |"
        )
    lines += ["", "## Вклад скрытого слоя", ""]
    for name, c in changes.items():
        lines.append(
            f"- Относительно {name} изменено {c['changed']} прогнозов. Исправлено {c['corrected']} ошибок, потеряно {c['lost_correct']} верных решений. По порогу 3 °C добавлено {c['3']['recovered']} верных тревог, потеряно {c['3']['missed']}. По порогу 6 °C добавлено {c['4']['recovered']}, потеряно {c['4']['missed']}."
        )
    lines += [
        "",
        f"Скрытый слой полностью молчал в {silent.sum()} из {len(y)} окон ({silent.mean():.1%}), включая {activity['silent_ge3']} из {(y >= 3).sum()} скачков от 3 °C и {activity['silent_ge6']} из {(y == 4).sum()} от 6 °C.",
        "",
        "| Валидация | Активных в среднем | Молчали весь отрезок | Разных последовательностей | Размерность Hidden | Размерность памяти |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in features.items():
        v = item["val"]
        lines.append(
            f"| {name} | {v['mean_active']:.2f} | {v['never_fired']} | {v['unique_traces']} | {v['effective_dimension']:.2f} | {v['memory_dimension']:.2f} |"
        )
    lines += [
        "",
        "Эффективная размерность равна квадрату следа ковариационной матрицы спайков, делённому на сумму квадратов её элементов. Низкое значение означает, что вариация сосредоточена в небольшом числе направлений.",
        "",
        "Приблизительные 95% интервалы разности Macro-F1 новой модели и указанной альтернативы. Парный бутстрэп по блокам в 60 окон внутри отрезков, 3000 повторов. Последний блок может быть короче. Модели фиксированы.",
        "",
    ]
    for name, (lo, hi) in ci.items():
        lines.append(f"- {name} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Архитектура и проверка",
        "",
        "256 нейронов скрытого слоя получают по 42 случайных входа памяти. На каждом из четырёх порогов роста температуры (0,5, 1,5, 3, 6 °C) учитель награждает 32 нейрона ON или 32 OFF. После пятой эпохи веса квантуются, пороги рассчитываются на fit по 80, 90, 95 и 98 процентилям входного тока. Один такт на окно. Для обучения дерева использованы спайки уже зафиксированного слоя без учителя.",
        "",
        "Каждый из 80 нейронов дерева получает те же 84 связи от памяти с той же инициализацией, что у обычного дерева, и 32 новых связи от скрытого слоя. Первый узел видит все окна, второй — классы 1–4, третий — 1–2, четвёртый — 3–4. Выбор эпохи и настройка порогов по cal. Десять тактов голосования и один такт сброса. Четыре компаратора и пять выходов формируют решение. Всего 681 нейрон и 20 032 обучаемые связи.",
        "",
        f"Хост передаёт спайки между тремя графами и повторяет вход головы. Для 592 признаков и сброса требуется распределение по ядрам. Физический AltAI не проверялся. Скрытые спайки сверены на всех используемых отрезках. На {total} прогнозах val и test с учётом повторных запусков проверено совпадение KNP с независимым декодером. Дополнительно проверено {raw} прогнозов от исходных метрик.",
        "",
        "## Запуск из корня проекта",
        "",
        "Для повторения нужны сохранённые каталоги hybrid10_full, tree10_full, soft10_full и onoff8_full.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_expansion256.py --output runs/expansion256_repeat",
        "",
        "Для прогноза подайте NPZ с values[T,84] и metrics[84] в порядке ordinal/encoder.json. Новый файл начинает отрезок с пустой памятью.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/expansion256_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    compare(p.parse_args().output)
