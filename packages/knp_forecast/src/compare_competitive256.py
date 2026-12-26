"""Paired held-out comparison and audit of top-two reward assignments."""

import argparse
from pathlib import Path

import numpy as np
from compare_expansion256 import read
from compare_tree10 import RUNS, paired_interval
from competitive256 import top_two
from evaluate_hybrid10 import dump, summary
from expansion256 import hidden_teacher
from multitick_head import load_data

NAMES = [
    "ordinal",
    "wta",
    "hybrid",
    "tree",
    "soft",
    "onoff",
    "expanded",
    "zero_hidden",
    "retuned",
    "competitive",
]
PAIRED = [*NAMES[:-1], "control", "competitive"]


def reward_stats(out, run, selector=top_two):
    d = out / "hidden"
    info = read(d / "training.json")
    mem, y = load_data(Path("runs/hybrid10_full") / out.parent.name / "ordinal", "fit")
    eligible = hidden_teacher(y)
    with (
        np.load(d / "initial.npz") as z,
        np.load(Path("runs/expansion256_full") / run / "hidden/initial.npz") as old,
    ):
        w = z["weights"]
        for k in ("weights", "head_mask"):
            np.testing.assert_array_equal(z[k], old[k])
    previous = None
    result = []
    for e, row in enumerate(info["epochs"], 1):
        with np.load(d / f"reward{e}.npz") as z:
            reward = z["reward"]
        np.testing.assert_array_equal(
            reward, selector(mem, w, eligible, info["seed"], e)
        )
        np.testing.assert_array_equal(
            reward.reshape(-1, 16, 16).sum(2), 2 * eligible[:, ::16]
        )
        hits = reward.sum(0).reshape(16, 16)
        np.testing.assert_array_equal(hits.ravel(), row["reward_counts"])
        # Each group has different support, so normalize before averaging.
        shares = hits / np.maximum(hits.sum(1, keepdims=True), 1)
        result.append(
            {
                "epoch": e,
                "never_rewarded": int((hits == 0).sum()),
                "top2_share": float(np.sort(shares, axis=1)[:, -2:].sum(1).mean()),
                "repeat_fraction": None
                if previous is None
                else float((previous & reward).sum() / reward.sum()),
                "hits": hits.tolist(),
            }
        )
        previous = reward
        with np.load(d / f"epoch{e}.npz") as z:
            w = z["weights"]
    return result


def verify_training(d, run):
    for part in ["global"] if d.name == "control" else ["global", "hidden"]:
        log = read(d / part / "training.json")
        if (
            not log["from_scratch"]
            or len(log["epochs"]) != 5
            or not all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"incomplete training in {d}/{part}")
        with (
            np.load(d / part / "initial.npz") as z,
            np.load(d / part / "epoch5.npz") as end,
        ):
            diff = np.abs(z["weights"] - end["weights"]) > 1e-7
            if diff[~z["head_mask"]].any() or not diff.any():
                raise ValueError("invalid updates")
            if part == "global":
                with np.load(Path("runs/hybrid10_full") / run / "initial.npz") as base:
                    for k in ("weights", "head_mask"):
                        np.testing.assert_array_equal(z[k][:336], base[k])
                if not diff[336:].any():
                    raise ValueError("no hidden connection updates")
    if read(d / "features.json")["mismatches"]:
        raise ValueError("hidden mismatches")


def paired_predictions(root, r, split):
    name = f"{split}_predictions.npz"
    with np.load(root / r / name) as z:
        a = {k: z[k] for k in ("timestamps", "y", "zero_hidden", "retuned", "votes")}
        a["competitive"] = z["global_wta"]
    for base, keys in [
        ("soft10_full", NAMES[:5]),
        ("onoff8_full", ["onoff"]),
        ("expansion256_full", ["expanded"]),
    ]:
        with np.load(Path("runs") / base / r / name) as z:
            for k in ["timestamps", "y"]:
                np.testing.assert_array_equal(a[k], z[k])
            for k in keys:
                a[k] = z[k]
            if base == "soft10_full":
                a["old_votes"] = z["votes"]
    if r in RUNS[:3]:
        with np.load((root / r).parent / "control" / name) as z:
            for k in ["timestamps", "y"]:
                np.testing.assert_array_equal(a[k], z[k])
            a["control"] = z["global_wta"]
            a["control_votes"] = z["votes"]
    return a


def selectivity(root):
    # Average per-neuron firing probabilities inside and outside the target.
    targets = []
    streams = {"control": [], "competitive": []}
    for run in RUNS[:3]:
        folder = root / run
        for name, path in [
            ("competitive", folder),
            ("control", folder.parent / "control"),
        ]:
            with np.load(path / "val_hidden.npz") as z:
                streams[name].append(z["hidden"])
        _, y = load_data(
            Path("runs/hybrid10_full") / folder.parent.name / "ordinal", "val"
        )
        targets.append(hidden_teacher(y[: len(streams["competitive"][-1])]))
    target = np.concatenate(targets)
    result = {}
    for name, parts in streams.items():
        h = np.concatenate(parts)
        positive = (h * target).sum(0) / target.sum(0)
        negative = (h * ~target).sum(0) / (~target).sum(0)
        result[name] = (positive - negative).reshape(4, 2, 32).mean(2).tolist()
    return result


def compare(root):
    contrasts = selectivity(root)
    rows = {}
    controls = {}
    diagnostics = {}
    samples = []
    checked = raw = 0
    for r in RUNS:
        d = root / r
        folders = [d]
        if r in RUNS[:3]:
            control = d.parent / "control"
            folders.append(control)
            with (
                np.load(d / "global/initial.npz") as z,
                np.load(control / "global/initial.npz") as ref,
            ):
                for k in ("weights", "head_mask"):
                    np.testing.assert_array_equal(z[k], ref[k])
        for folder in folders:
            verify_training(folder, r)
            for m in read(folder / "metrics.json").values():
                if m["mismatches"]:
                    raise ValueError("decision mismatch")
                checked += m["checked"]
                raw += m["raw_windows"]
        diagnostics[r] = {
            "top2": reward_stats(d, r),
            "old": read(Path("runs/expansion256_full") / r / "features.json")[
                "activity"
            ]["val"],
            "new": read(d / "features.json")["activity"]["val"],
        }
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            a = paired_predictions(root, r, split)
            rows[r + " " + split] = [summary(a[k], a["y"])["macro_f1"] for k in NAMES]
            if r in RUNS[:3]:
                controls[r + " " + split] = summary(a["control"], a["y"])["macro_f1"]
                if split == "val":
                    samples.append(a)
    for s in ["val", "test"]:
        rows["f60 mean " + s] = np.mean(
            [rows[r + " " + s] for r in RUNS[2:]], axis=0
        ).tolist()
    a = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("overlap")
    y = a["y"]
    pooled = {k: summary(a[k], y) for k in PAIRED}
    rows["pooled seed0"] = [pooled[n]["macro_f1"] for n in NAMES]
    ci = paired_interval(samples, PAIRED)
    silent = {
        k: int((a[v].sum(1) == 0).sum())
        for k, v in [
            ("wta", "old_votes"),
            ("control", "control_votes"),
            ("competitive", "votes"),
        ]
    }
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "rows": rows,
            "control": controls,
            "pooled": pooled,
            "diagnostics": diagnostics,
            "contrasts": contrasts,
            "silent": silent,
            "ci95": ci,
            "checked": checked,
            "raw": raw,
        },
    )
    lines = [
        "# Competitive Hidden + Global WTA",
        "",
        "Классификация нагрева процессора на минуту вперёд. Все обновления весов выполняет Resource STDP в KNP CPU. Скрытый слой и выход обучены последовательно с нуля по пять эпох. Кодировщик и память из 336 нейронов сохранены от предыдущих запусков.",
        "",
        "## Как устроена конкуренция",
        "",
        "Скрытый слой из 256 нейронов разделён на 16 групп по 16. Для каждого порога 0,5, 1,5, 3 и 6 °C есть две группы ON и две OFF. Метка определяет восемь подходящих групп на окно. В начале каждой эпохи хост по текущим весам и спайкам памяти выбирает в каждой из них два максимальных входных тока, случайно разрешая равенство. Итого 16 линий получают дофаминовую награду вместо 128. Базовая поправка d_h учитывает реальную частоту наград каждого нейрона. Соперничество действует при обучении. На прогнозе учителя и отбора Top-2 нет.",
        "",
        "После пятой эпохи веса квантуются, пороги скрытого слоя фиксируются по квантилям 80%, 90%, 95% и 98% на fit. Каждый из 50 нейронов Global WTA имеет 84 прямых входа от памяти и 32 от скрытого слоя. Пять групп по 10 голосуют 10 тактов. Десять компараторов и пять выходов выбирают победителя, при равенстве выигрывает меньший класс. Пороги и эпоха головы выбраны по Macro-F1 на cal. В модели 657 нейронов и 16 552 обучаемые связи. Хост передаёт спайки между графами, повторяет вход и добавляет такт сброса. Для 592 признаков и линий сброса требуется несколько ядер. Физический AltAI не проверялся.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Дерево | Soft | ON/OFF | Hidden + дерево | Без Hidden | Без Hidden¹ | Top-2 + WTA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in rows.items():
        lines.append("| " + k + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"Строка pooled объединяет результаты для {len(y)} окон seed 0 на непересекающихся отрезках 60–70%, 70–80% и 80–100% ряда. Первые 40%, 50% или 60% использованы для обучения, следующие 20% для калибровки. Средние f60 рассчитаны по трём инициализациям на одних окнах. Внешний test предшествует обучению. Эти данные уже использовались для сравнения моделей.",
        "",
        "В двух расчётах «Без Hidden» обнулены скрытые спайки в обученной модели при сохранении порогов и при их повторной настройке на cal (¹).",
        "",
        "## Контроль с одинаковой Global WTA",
        "",
        "Для каждого разбиения seed 0 дополнительно обучена с нуля такая же Global WTA на спайках старого Hidden из expansion256_full, где вознаграждалась вся подходящая группа. Начальные веса и связи обеих голов совпадают. Это сравнение изолирует схему награды скрытого слоя с соответствующей поправкой d_h при одинаковой процедуре калибровки.",
        "",
        "| Отрезок | Вся группа | Top-2 |",
        "|---|---:|---:|",
    ]
    for k, v in controls.items():
        lines.append(f"| {k} | {v:.4f} | {rows[k][-1]:.4f} |")
    lines += [
        f"| pooled seed0 | {pooled['control']['macro_f1']:.4f} | {pooled['competitive']['macro_f1']:.4f} |",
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
        f"Все 50 нейронов WTA молчали на {silent['wta']} окнах исходной WTA, на {silent['control']} с прежним Hidden и на {silent['competitive']} с Top-2.",
        "",
        "## Разнообразие и концентрация наград",
        "",
        "| Запуск | Размерность до | После | Молчащих нейронов после | Доля наград у двух лидеров | Повтор победителей |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, d in diagnostics.items():
        last = d["top2"][-1]
        lines.append(
            f"| {k} | {d['old']['effective_dimension']:.2f} | {d['new']['effective_dimension']:.2f} | {d['new']['never_fired']} | {last['top2_share']:.1%} | {last['repeat_fraction']:.1%} |"
        )
    lines += [
        "",
        "Размерность на валидации измерена как квадрат следа ковариационной матрицы спайков, делённый на сумму квадратов её элементов. Доля наград двух самых частых победителей в пятой эпохе усреднена по 16 группам. Повтор показывает, какая доля наград пятой эпохи пришлась на тех же нейронов на тех же обучающих окнах, что и в четвёртой.",
        "",
        "## Связь спайков с целевым событием",
        "",
        "Для каждого нейрона из частоты срабатывания на его целевых окнах вычтена частота на остальных окнах. В таблице среднее по 32 нейронам каждой полярности, в процентных пунктах на объединённой валидации. Для ON целевое событие — достижение порога, для OFF — нагрев ниже него. Отрицательное значение означает более частые спайки вне целевой группы.",
        "",
        "| Порог | OFF до | OFF Top-2 | ON до | ON Top-2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for j, threshold in enumerate(["0,5", "1,5", "3", "6"]):
        lines.append(
            f"| {threshold} °C | "
            + " | ".join(
                f"{100 * contrasts[g][j][i]:+.1f}"
                for i in (0, 1)
                for g in ("control", "competitive")
            )
            + " |"
        )
    lines += [
        "",
        "Приблизительные 95% интервалы для разности Macro-F1 Top-2 и каждой модели. Парный бутстрэп по блокам из 60 окон внутри отрезков, последний блок может быть короче. 3000 повторов с фиксированными моделями.",
        "",
    ]
    for name, (lo, hi) in ci.items():
        lines.append(f"- {name} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Проверка и запуск",
        "",
        f"Проверены все маски наград по эпохам. С учётом повторных запусков и контролей решения KNP на {checked} окнах val и test совпали с независимым расчётом. Проверены {raw} прогнозов от исходных метрик.",
        "",
        "Из корня проекта с сохранёнными запусками hybrid10_full, soft10_full, onoff8_full и expansion256_full",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_competitive256.py --output runs/competitive256_repeat",
        "",
        "Для прогноза нужен NPZ с values[T,84] и metrics[84] в порядке ordinal/encoder.json. Каждый запуск начинает новый отрезок с пустой памятью.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/competitive256_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    compare(p.parse_args().output)
