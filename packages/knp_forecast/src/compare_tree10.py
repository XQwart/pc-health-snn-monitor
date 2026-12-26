"""Paired chronological comparison, preserving seed and split boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_hybrid10 import dump, summary
from train_tree10 import NODES

RUNS = ["f40/seed0", "f50/seed0", "f60/seed0", "f60/seed1", "f60/seed2"]
NAMES = ["ordinal", "wta", "hybrid", "conditional", "tree"]


def paired_interval(samples, names=NAMES):
    rng = np.random.default_rng(42)
    draws = np.zeros((3000, len(names), 5, 5), int)
    for a in samples:

        def cm(i, key, a=a):
            ids = 5 * a["y"][i : i + 60].astype(int) + a[key][i : i + 60]
            return np.bincount(ids, minlength=25).reshape(5, 5)

        blocks = np.array(
            [[cm(i, k) for k in names] for i in range(0, len(a["y"]), 60)]
        )
        draws += blocks[rng.integers(len(blocks), size=(len(draws), len(blocks)))].sum(
            1
        )
    f1 = (
        2
        * np.diagonal(draws, axis1=-2, axis2=-1)
        / np.maximum(draws.sum(-1) + draws.sum(-2), 1)
    ).mean(-1)
    return {
        k: np.percentile(f1[:, -1] - f1[:, j], [2.5, 97.5]).tolist()
        for j, k in enumerate(names[:-1])
    }


def compare(baseline, root):
    rows = {}
    data = {}
    for run in RUNS:
        folder = root / run
        for name in NODES:
            train = json.loads((folder / name / "training.json").read_text())
            if (
                not train["from_scratch"]
                or len(train["epochs"]) != 5
                or not all(
                    e["matched_relays"] and e["final_teacher_reset"]
                    for e in train["epochs"]
                )
            ):
                raise ValueError(f"incomplete training in {run}/{name}")
        for split in ["val", "test"] if run.startswith("f60") else ["val"]:
            filename = f"{split}_predictions.npz"
            with (
                np.load(folder / filename) as tree,
                np.load(baseline / run / filename) as old,
            ):
                for key in ["timestamps", "y"]:
                    np.testing.assert_array_equal(tree[key], old[key])
                a = {**dict(old), **dict(tree)}
            data[run, split] = a
            rows[f"{run} {split}"] = [summary(a[k], a["y"])["macro_f1"] for k in NAMES]
    for split in ["val", "test"]:
        for r in RUNS[3:]:
            for k in ["timestamps", "y"]:
                np.testing.assert_array_equal(
                    data[r, split][k], data[RUNS[2], split][k]
                )
        rows[f"f60 mean {split}"] = np.mean(
            [rows[f"{r} {split}"] for r in RUNS[2:]], 0
        ).tolist()
    samples = [data[r, "val"] for r in RUNS[:3]]
    a = {
        k: np.concatenate([s[k] for s in samples])
        for k in NAMES + ["y", "timestamps", "bits"]
    }
    if not np.all(np.diff(a["timestamps"].astype(np.int64)) > 0):
        raise ValueError("overlap or unsorted evaluation data")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in NAMES}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in NAMES]
    ci = paired_interval(samples)
    flow = {}
    for k in (3, 4):
        active = y >= k
        counts = [int(active.sum())]
        for j in [0, 1] if k == 3 else [0, 1, 3]:
            active = active & a["bits"][:, j]
            counts.append(int(active.sum()))
        flow[str(k)] = counts
        if counts[-1] != pooled["tree"][str(k)]["tp"]:
            raise ValueError("unexpected path")
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "macro_f1": rows,
            "pooled": pooled,
            "tree_minus_baseline_ci95": ci,
            "positive_flow": flow,
        },
    )
    lines = [
        "# Иерархический классификатор нагрева CPU за следующую минуту",
        "",
        "К общей памяти из 336 AltAILIF подключены четыре бинарных узла. В каждом две популяции по 10 нейронов голосуют 10 тактов. Четыре компаратора и пять выходных нейронов реализуют дерево в KNP. Узлы работают параллельно, выход учитывает только выбранный путь. Всего 425 нейронов. Хост повторяет спайки памяти и подаёт сброс на один такт.",
        "",
        "Каждый узел обучен с нуля пять эпох Resource STDP на своей части fit. Первый видит все классы, второй — классы 1–4, третий — 1–2, четвёртый — 3–4. Память и кодировщик взяты из hybrid10_full. Для каждого узла эпоха и пороги выбраны по бинарному Macro-F1 на соответствующем подмножестве cal. В колонке «Раздельно» показан расчёт с этими порогами. В колонке «Дерево» пороги разности голосов дополнительно настроены по общему Macro-F1 на cal и проверены в KNP CPU. Физический чип не проверялся.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Раздельно | Дерево |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in rows.items():
        lines.append("| " + key + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"Строка pooled объединяет предсказания для {len(y)} временных окон при seed 0 с трёх непересекающихся отрезков ряда 60–70%, 70–80%, 80–100%. На каждом шаге первые 40%, 50% или 60% ряда используются для обучения, следующие 20% для калибровки. Строки mean усредняют три инициализации на одних окнах. Внешний test предшествует обучению. Все отрезки уже использовались при сравнении архитектур.",
        "",
        "## F1 каждого класса на объединённых окнах",
        "",
        "| Модель | <0,5 °C | 0,5–1,5 °C | 1,5–3 °C | 3–6 °C | ≥6 °C |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in pooled.items():
        lines.append(
            "| " + name + " | " + " | ".join(f"{v:.4f}" for v in m["class_f1"]) + " |"
        )
    lines += [
        "",
        "Левая граница каждого диапазона включена, правая исключена. Число окон по классам в порядке от 0 до 4 — "
        + ", ".join(map(str, np.bincount(y, minlength=5)))
        + ".",
        "",
        "## Скачки температуры на объединённых окнах",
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
                " / ".join(str(m[k][v]) for v in ("tp", "fp", "fn")) for k in ["3", "4"]
            )
            + " |"
        )
    lines += [
        "",
        "Число оставшихся истинных скачков после каждого решения на пути от корня. Для ≥3 °C нужны первые два узла, для ≥6 °C дополнительно нужен узел 3–4.",
        "",
    ]
    for r, sample in zip(RUNS[:3], samples):
        hits = sample["y"] == 4
        chain = [int(hits.sum())]
        for node in [0, 1, 3]:
            hits = hits & sample["bits"][:, node]
            chain.append(int(hits.sum()))
        lines.append(f"- {r}, ≥6 °C — " + " → ".join(map(str, chain)))
    for k, c in flow.items():
        lines.append(f"- Класс ≥{k} — " + " → ".join(map(str, c)))
    lines += [
        "",
        "Приблизительные 95% интервалы для разности Macro-F1 дерева и указанной модели. Парный бутстрэп по блокам из 60 окон внутри отрезков, последний блок может быть короче. 3000 повторов с фиксированными моделями.",
        "",
    ]
    for k, (lo, hi) in ci.items():
        lines.append(f"- {k} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Запуск из корня проекта",
        "",
        "Для повторения эксперимента нужен предыдущий каталог runs/hybrid10_full и новый путь для результатов.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_tree10.py --output runs/tree10_repeat",
        "",
        "Для прогноза нужен NPZ с values[T,84] и строковым массивом metrics[84] в порядке ordinal/encoder.json. Память сбрасывается в начале каждого файла.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/tree10_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, default=Path("runs/hybrid10_full"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    compare(args.baseline, args.output)
