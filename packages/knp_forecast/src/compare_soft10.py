"""Compare model decisions on the same timestamps, including paired alert changes."""

import sys
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary

NAMES = ["ordinal", "wta", "hybrid", "tree", "soft"]


def compare(root):
    samples = []
    rows = {}
    for r in RUNS:
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            with np.load(root / r / f"{split}_predictions.npz") as z:
                a = dict(z)
            if split == "val" and r in RUNS[:3]:
                samples.append(a)
            rows[f"{r} {split}"] = [summary(a[k], a["y"])["macro_f1"] for k in NAMES]
    for split in ["val", "test"]:
        rows[f"f60 mean {split}"] = np.mean(
            [rows[f"{r} {split}"] for r in RUNS[2:]], axis=0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlap")
    pooled = {k: summary(a[k], a["y"]) for k in NAMES}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in NAMES]
    ci = paired_interval(samples, NAMES)
    changes = {}
    for k in [3, 4]:
        pos = a["y"] >= k
        old = a["tree"] >= k
        new = a["soft"] >= k
        changes[str(k)] = {
            "recovered": int((pos & ~old & new).sum()),
            "lost": int((pos & old & ~new).sum()),
            "fp_added": int((~pos & ~old & new).sum()),
            "fp_removed": int((~pos & old & ~new).sum()),
        }
    silent = a["votes"].sum(1) == 0
    changed = int((a["soft"] != a["tree"]).sum())
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "macro_f1": rows,
            "pooled": pooled,
            "soft_minus_baseline_ci95": ci,
            "changed": changed,
            "silent_wta": int(silent.sum()),
            "silent_wta_extreme": int((silent & (a["y"] == 4)).sum()),
            "alert_changes": changes,
        },
    )
    lines = [
        "# Мягкое голосование WTA и четырёх специалистов",
        "",
        "Пять запусков используют сохранённые веса Resource STDP из hybrid10_full и tree10_full. Дополнительного обучения синапсов нет. На cal выбран максимум Macro-F1 из 375 комбинаций целочисленных коэффициентов. У двух последних узлов общий коэффициент. При равенстве баллов побеждает меньший номер класса.",
        "",
        "Каждый класс получает голоса своей группы WTA за 10 тактов. Каждый относящийся к классу узел добавляет бонус за согласие или вычитает его за несогласие. Жёсткой блокировки нет. Сеть включает 336 нейронов памяти, 50 глобальной головы, 80 специалистов, 4 пороговых узла, 10 компараторов и 5 выходов. Хост передаёт спайки между памятью и головой и добавляет такт сброса. Физический чип не проверялся.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Дерево | Мягкое голосование |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in rows.items():
        lines.append("| " + key + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"Объединённая строка pooled рассчитана по {len(a['y'])} окнам seed 0 с непересекающихся отрезков 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% и 60% использованы для обучения, следующие 20% для калибровки. Средние f60 по трём инициализациям. Внешний test предшествует обучению, все отрезки уже использовались при сравнении архитектур.",
        "",
        "## Скачки за минуту на объединённых окнах",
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
        f"Относительно дерева изменились {changed} предсказаний. Глобальная WTA не дала ни одного спайка в {silent.sum()} из {len(silent)} окон, в том числе в {(silent & (a['y'] == 4)).sum()} из {(a['y'] == 4).sum()} случаев нагрева от 6 °C. В этих окнах решение определяют только специалисты.",
        "",
    ]
    for k, c in changes.items():
        lines.append(
            f"- ≥{3 if k == '3' else 6} °C — возвращено {c['recovered']}, потеряно {c['lost']}, ложных тревог добавлено {c['fp_added']}, устранено {c['fp_removed']}."
        )
    lines += [
        "",
        "Приблизительные 95% интервалы разности Macro-F1 мягкого голосования и каждой модели по 3000 парным бутстрэп-выборкам. Блоки по 60 окон внутри каждого отрезка, последний блок может быть короче. Обученные веса зафиксированы.",
        "",
    ]
    for k, (lo, hi) in ci.items():
        lines.append(f"- {k} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Запуск из корня проекта",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_soft10.py --output runs/soft10_repeat",
        "",
        "На вход прогноза подаётся NPZ с values[T,84] и строковым массивом metrics[84] в порядке ordinal/encoder.json. Каждый файл начинает новый отрезок.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/soft10_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
