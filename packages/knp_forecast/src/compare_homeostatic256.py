"""Paired audit of the homeostatic and unmodified competitive teachers."""

import argparse
from pathlib import Path

import numpy as np
from compare_competitive256 import paired_predictions, reward_stats, verify_training
from compare_expansion256 import impact, read
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from homeostatic256 import GAIN, PRIOR, TARGET, balanced_top_two

BASE = Path("runs/competitive256_full")
NAMES = [
    "ordinal",
    "wta",
    "hybrid",
    "tree",
    "soft",
    "onoff",
    "expanded",
    "competitive",
    "zero_hidden",
    "retuned",
    "homeo",
]


def audit_run(folder, r):
    verify_training(folder, r)
    for layer in ["hidden", "global"]:
        with (
            np.load(folder / layer / "initial.npz") as now,
            np.load(BASE / r / layer / "initial.npz") as prev,
        ):
            for k in ["weights", "head_mask"]:
                np.testing.assert_array_equal(now[k], prev[k])
    new = reward_stats(folder, r, balanced_top_two)
    old = reward_stats(BASE / r, r)
    return {
        "new": new,
        "old": old,
        "new_features": read(folder / "features.json")["activity"]["val"],
        "old_features": read(BASE / r / "features.json")["activity"]["val"],
    }


def compare(root):
    audits = {}
    samples = []
    rows = {}
    checked = raw = 0
    for r in RUNS:
        folder = root / r
        audits[r] = audit_run(folder, r)
        report = read(folder / "metrics.json")
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = paired_predictions(BASE, r, split)
            with np.load(folder / f"{split}_predictions.npz") as z:
                for k in ("timestamps", "y"):
                    np.testing.assert_array_equal(z[k], a[k])
                a.update(
                    homeo=z["global_wta"],
                    homeo_votes=z["votes"],
                    zero_hidden=z["zero_hidden"],
                    retuned=z["retuned"],
                )
            if report[split]["checked"] != len(a["y"]) or report[split]["mismatches"]:
                raise ValueError("native mismatch")
            checked += len(a["y"])
            raw += report[split]["raw_windows"]
            if split == "val" and r in RUNS[:3]:
                samples.append(a)
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in NAMES]
    for split in ["val", "test"]:
        rows["f60 mean " + split] = np.mean(
            [rows[r + " " + split] for r in RUNS[2:]], 0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlap")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in NAMES}
    rows["pooled seed0"] = [pooled[k]["macro_f1"] for k in NAMES]
    ci = paired_interval(samples, NAMES)
    silent = {
        k: int((a[v].sum(1) == 0).sum())
        for k, v in [
            ("wta", "old_votes"),
            ("competitive", "votes"),
            ("homeo", "homeo_votes"),
        ]
    }
    delta = impact(
        {"y": y, "expanded": a["homeo"], "competitive": a["competitive"]}, "competitive"
    )
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "macro_f1": rows,
            "pooled": pooled,
            "ci95": ci,
            "changes": delta,
            "diagnostics": audits,
            "silent": silent,
            "checked": checked,
            "raw": raw,
            "gain": GAIN,
            "prior": PRIOR,
            "target": TARGET,
        },
    )
    lines = [
        "# Homeostatic Competitive Hidden + Global WTA",
        "",
        "Прогноз нагрева CPU за следующую минуту. Основное сравнение — одинаковые инициализации, выборки и связи с обычным Competitive Hidden. Изменён только выбор получателей награды скрытого слоя. В каждой из пяти моделей скрытый слой и выходная голова обучены с нуля по пять эпох Resource STDP в KNP CPU.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Дерево | Soft | ON/OFF | Hidden + дерево | Top-2 | Без Hidden | Без Hidden¹ | Гомеостаз |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in rows.items():
        lines.append("| " + k + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"В pooled объединены прогнозы для {len(y)} окон seed 0 на последовательных отрезках 60–70%, 70–80% и 80–100% ряда. Для обучения использованы первые 40%, 50% и 60%, для калибровки следующие 20%. Средние f60 рассчитаны по трём инициализациям. Внешний test хронологически предшествует обучению. Данные уже использовались при сравнении моделей.",
        "",
        "В двух контролях «Без Hidden» у обученной модели с гомеостазом отключены скрытые спайки. В первом сохранены пороги, во втором (¹) пороги заново настроены по cal. Обе оценки рассчитаны по весам без дополнительного обучения.",
        "",
        "## Конкуренция на пятой эпохе",
        "",
        "| Запуск | Награды двух лидеров до | После | Без наград до | После | Размерность до | После |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in audits.items():
        old, new = d["old"][-1], d["new"][-1]
        lines.append(
            f"| {name} | {old['top2_share']:.1%} | {new['top2_share']:.1%} | {old['never_rewarded']} | {new['never_rewarded']} | {d['old_features']['effective_dimension']:.2f} | {d['new_features']['effective_dimension']:.2f} |"
        )
    lines += [
        "",
        "Доля двух наиболее частых победителей усреднена по 16 группам. При равномерном распределении ожидается 12,5%. Эффективная размерность на валидации равна квадрату следа ковариационной матрицы спайков, делённому на сумму квадратов её элементов.",
        "",
        "## Скачки на объединённых окнах",
        "",
        "| Модель | ≥3 °C верно / ложно / пропущено | ≥6 °C верно / ложно / пропущено |",
        "|---|---|---|",
    ]
    for k, m in pooled.items():
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join(
                " / ".join(str(m[j][v]) for v in ["tp", "fp", "fn"]) for j in ["3", "4"]
            )
            + " |"
        )
    lines += [
        "",
        f"Относительно Top-2 изменилось {delta['changed']} прогнозов. Исправлено {delta['corrected']} ошибок, потеряно {delta['lost_correct']} верных решений. Вся выходная голова молчала на {silent['homeo']} окнах с гомеостазом и на {silent['competitive']} с обычным Top-2.",
        "",
        "Приблизительные 95% интервалы разности Macro-F1 модели с гомеостазом и указанной модели. Парный бутстрэп с 3000 повторами по блокам из 60 окон внутри отрезков. Последний блок может быть короче. Модели фиксированы.",
        "",
    ]
    for k, (lo, hi) in ci.items():
        lines.append(f"- {k} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Метод",
        "",
        "Кодировщик и 336 нейронов памяти сохранены от предыдущих экспериментов. 256 скрытых нейронов разбиты на 16 групп по 16. Для каждого из четырёх порогов 0,5, 1,5, 3, 6 °C учитель выбирает две группы ON или две OFF. В каждой подходящей группе награждаются два победителя. На нейрон приходится 42 входа памяти.",
        "",
        r"В начале эпохи хост рассчитывает входные токи по весам начала эпохи. Для каждого окна по порядку используется оценка $S_i = I_i - 4\sigma_g(r_i-0.125)$, где $\sigma_g$ — стандартное отклонение токов в текущей группе, а $r_i=(w_i+4)/(n_g+32)$. Число побед $w_i$ и число подходящих окон $n_g$ учитывают только предыдущие окна этой эпохи. Счётчики обнуляются в начале эпохи. Равенства разрешаются воспроизводимо. Коэффициент 4 и 32 условных наблюдения заданы до оценки, без поиска по валидации.",
        "",
        "Веса изменяет KNP. После пятой эпохи скрытый слой квантуется. Пороги по квантилям fit фиксируются. На прогнозе конкуренция за награду выключена. Пять групп по десять выходных нейронов получают 84 прямые связи с памятью и 32 со скрытым слоем. Десять тактов голосования, один такт сброса. Десять компараторов и пять нейронов победителя реализуют решение. Пороги и эпоха головы выбираются по cal. Всего 657 нейронов, 16 552 обучаемые связи. Хост передаёт спайки между графами. Физический AltAI не проверялся.",
        "",
        f"Сверены начальные веса, маски наград по эпохам и решения KNP для {checked} окон val и test с учётом повторных запусков. От исходной телеметрии проверены {raw} окон.",
        "",
        "## Запуск из корня проекта",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/compare_homeostatic256.py --output runs/homeostatic256_full",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_homeostatic256.py --output runs/homeostatic256_repeat",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/homeostatic256_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    compare(p.parse_args().output)
