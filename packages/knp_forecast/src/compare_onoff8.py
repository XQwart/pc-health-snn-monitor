"""Recompute paired metrics and silence rates from held-out predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from native_classifier import decode_ordinal

NAMES = ["ordinal", "wta", "hybrid", "tree", "soft", "on_only", "onoff"]


def legacy_scores(reference, seed, split):
    paths = {"Population 4×8": f"ordinal_4x8/pop{seed or ''}"}
    for n in [42, 84, 168]:
        paths[f"Sparse 4×8, {n} входов"] = f"ordinal_sparse48/f{n}_s{seed}"
    for n in [2, 10]:
        paths[f"WTA 1 такт, награда {n}/10"] = f"column_wta_5x10/w{n}_s{seed}"
    values = {}
    for name, path in paths.items():
        d = Path("runs") / path
        with np.load(d / f"{split}_events.npz") as z:
            np.testing.assert_array_equal(z["timestamps"], reference["timestamps"])
            np.testing.assert_array_equal(z["classes"], reference["y"])
        values[name] = json.loads((d / "quantized_metrics.json").read_text())[
            "quantized"
        ][split]["macro_f1"]
    return values


def compare(root, baseline):
    rows = {}
    samples = []
    old = {}
    windows = 0
    for run in RUNS:
        folder = root / run
        metrics = json.loads((folder / "metrics.json").read_text())
        for split in ["val", "test"] if run.startswith("f60") else ["val"]:
            filename = f"{split}_predictions.npz"
            with (
                np.load(folder / filename) as z,
                np.load(baseline / run / filename) as prev,
            ):
                for key in ("timestamps", "y"):
                    np.testing.assert_array_equal(z[key], prev[key])
                a = {**dict(prev), **dict(z)}
            if metrics[split]["mismatches"] or metrics[split]["checked"] != len(a["y"]):
                raise ValueError("missing native verification")
            windows += len(a["y"])
            if split == "val" and run in RUNS[:3]:
                with np.load(folder / "parameters.npz") as params:
                    a["fixed_on"] = decode_ordinal(
                        a["counts"][:, :, 1] >= params["cuts"]
                    )
                samples.append(a)
            if run.startswith("f60"):
                old[run + " " + split] = legacy_scores(a, int(run[-1]), split)
            rows[run + " " + split] = [summary(a[n], a["y"])["macro_f1"] for n in NAMES]
    legacy = {}
    for split in ["val", "test"]:
        rows["f60 mean " + split] = np.mean(
            [rows[r + " " + split] for r in RUNS[2:]], 0
        ).tolist()
        legacy[split] = {
            k: float(np.mean([old[r + " " + split][k] for r in RUNS[2:]]))
            for k in old[RUNS[2] + " " + split]
        }
    a = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    if not np.all(np.diff(a["timestamps"]) > 0):
        raise ValueError("timestamps overlap")
    y = a["y"]
    pooled = {n: summary(a[n], y) for n in NAMES}
    pooled["fixed_on"] = summary(a["fixed_on"], y)
    rows["pooled seed0"] = [pooled[n]["macro_f1"] for n in NAMES]
    ci = paired_interval(samples, NAMES)
    counts = a["counts"]
    silent = counts.sum((1, 2)) == 0
    stats = {
        "windows": len(y),
        "both_active": (counts > 0).all(2).sum(0).tolist(),
        "fixed_changed": int((a["fixed_on"] != a["onoff"]).sum()),
        "both_silent_per_pair": (counts.sum(2) == 0).sum(0).tolist(),
        "off_silent": (counts[:, :, 0] == 0).sum(0).tolist(),
        "on_silent": (counts[:, :, 1] == 0).sum(0).tolist(),
        "all_silent": int(silent.sum()),
        "wta_silent": int((a["votes"].sum(1) == 0).sum()),
        "all_silent_extreme": int((silent & (y == 4)).sum()),
        "changed_without_off": int((a["on_only"] != a["onoff"]).sum()),
        "invalid_before_decode": int(
            (a["bits"][:, 1:] & ~a["bits"][:, :-1]).any(1).sum()
        ),
    }
    dump(
        root / "comparison.json",
        {
            "columns": NAMES,
            "macro_f1": rows,
            "legacy": old,
            "legacy_mean": legacy,
            "pooled": pooled,
            "onoff_minus_baseline_ci95": ci,
            "activity": stats,
            "verified_val_test": windows,
        },
    )
    lines = [
        "# Population Ordinal ON/OFF — нагрев CPU за следующую минуту",
        "",
        "Общие кодировщик и 336 нейронов памяти взяты из hybrid10_full. Все 64 выходных нейрона обучены с нуля в KNP CPU пять эпох Resource STDP, у каждого 84 входа. На каждом окне учитель отмечает восемь нейронов ON или восемь OFF для каждого из четырёх порогов. Целевой сигнал поступает на десятом такте. При прогнозе учителя нет.",
        "",
        "Граф из 409 нейронов включает память, 64 нейрона популяций, четыре компаратора и пять выходов. Хост повторяет спайки памяти 10 тактов и подаёт сброс. Каждый компаратор проверяет, достигла ли разность ON − OFF своего порога. Побеждает старший активный порог, при отсутствии активных порогов выбирается класс 0. Веса квантованы. Физический чип не проверялся.",
        "",
        "На cal для каждой пары выбираются пороги нейронов и разности по бинарному Macro-F1. Затем пороги разности уточняются по пяти классам и выбирается эпоха с максимальным Macro-F1. Контроль «Только ON» использует ту же эпоху, веса и пороги нейронов ON, с отдельной настройкой порогов голосов на cal. Это расчёт без OFF на выходе, без переобучения.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Ordinal | WTA | Гибрид | Дерево | Soft | Только ON | ON/OFF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in rows.items():
        lines.append("| " + k + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines += [
        "",
        f"Строка pooled объединяет {len(y)} окон seed 0 с непересекающихся отрезков 60–70%, 70–80% и 80–100% ряда. Для обучения использованы первые 40%, 50% и 60%, для калибровки следующие 20%. Строки mean усредняют три инициализации на одних данных. Внешний test по времени предшествует обучению. Отрезки использовались в прошлых экспериментах.",
        "",
        "## Ранние однотактовые модели",
        "",
        "Средние по трём инициализациям после квантизации. Временные метки и классы совпали с f60. Для первых двух отрезков этих запусков нет.",
        "",
        "| Модель | Последний отрезок | Внешний test |",
        "|---|---:|---:|",
    ]
    for k, v in legacy["val"].items():
        lines.append(f"| {k} | {v:.4f} | {legacy['test'][k]:.4f} |")
    lines += [
        "",
        "## Скачки на объединённых окнах",
        "",
        "| Голова | ≥3 °C верно / ложно / пропущено | ≥6 °C верно / ложно / пропущено |",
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
        "## Активность на объединённых окнах",
        "",
        f"Все 64 нейрона молчали на {stats['all_silent']} из {len(y)} окон ({silent.mean():.1%}), включая {stats['all_silent_extreme']} из {(y == 4).sum()} скачков от 6 °C. У WTA полностью пустых окон было {stats['wta_silent']}. Отключение OFF с повторной калибровкой изменило {stats['changed_without_off']} решений. До выбора старшего бита у ON/OFF встретилось {stats['invalid_before_decode']} нарушений порядка.",
        "",
        f"Если отключить OFF и оставить пороги прежними (fixed_on), число изменённых прогнозов составит {stats['fixed_changed']}. Macro-F1 без вычитания OFF при этих порогах составляет {pooled['fixed_on']['macro_f1']:.4f}.",
        "",
        "| Порог | Молчит OFF | Молчит ON | Молчат обе | Активны обе |",
        "|---|---:|---:|---:|---:|",
    ]
    for j, name in enumerate(["0,5", "1,5", "3", "6"]):
        lines.append(
            f"| {name} °C | "
            + " | ".join(
                f"{stats[k][j] / len(y):.1%}"
                for k in [
                    "off_silent",
                    "on_silent",
                    "both_silent_per_pair",
                    "both_active",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Приблизительные 95% интервалы разности Macro-F1 ON/OFF и каждой модели по 3000 парным бутстрэп-выборкам. Блоки по 60 окон внутри отрезков, последний блок может быть короче. Модели фиксированы.",
        "",
    ]
    for k, (lo, hi) in ci.items():
        lines.append(f"- {k} [{lo:+.4f}, {hi:+.4f}]")
    lines += [
        "",
        "## Воспроизведение",
        "",
        f"На {windows} прогнозах val и test с учётом повторных запусков KNP совпал с независимым декодером. На первых 128 окнах каждого из этих отрезков дополнительно проверены голоса и прогноз из исходной телеметрии.",
        "",
        "Из корня проекта с сохранёнными каталогами предыдущих экспериментов и новым выходным каталогом",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/run_onoff8.py --output runs/onoff8_repeat",
        "",
        "Входной NPZ содержит values[T,84] и metrics[84] в порядке ordinal/encoder.json. Каждый файл начинает новый отрезок.",
        "",
        "    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/onoff8_full/f60/seed0 --input telemetry.npz --output predicted.npz",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=Path("runs/soft10_full"))
    args = p.parse_args()
    compare(args.output, args.baseline)
