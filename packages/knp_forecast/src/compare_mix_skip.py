"""Audit fitted masks and compare four paired Global WTA variants."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_selected_skip import measure, paired
from compare_tree10 import RUNS, paired_interval
from encoder_skip import inputs
from evaluate_hybrid10 import dump
from forecast_data import load_split
from mix_encoder_skip import LIMIT, RANDOM, SELECTED

MODELS = ("base", "random", "selected", "skip")
LABELS = ("База", "32 случайных", "32 по отбору", "16 + 16")


def wiring(folder, spikes):
    lines = np.load(folder / "lines.npy")
    with np.load(folder / "global/initial.npz") as init:
        mask = init["head_mask"][592:]
    np.testing.assert_array_equal(mask.sum(0), np.full(50, 32))
    ids = np.array([lines[col] for col in mask.T])
    if (folder / "selection.npz").exists():
        with np.load(folder / "selection.npz") as z:
            if "ids" in z:
                np.testing.assert_array_equal(ids, np.sort(z["ids"], axis=1))
    # Exclude pairs with a constant channel; report their count explicitly.
    pairs = np.triu_indices(32, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.concatenate(
            [np.abs(np.corrcoef(spikes[:, row], rowvar=False)[pairs]) for row in ids]
        )
    valid = values[np.isfinite(values)]
    return {
        "distinct": len(lines),
        "mean_abs": float(valid.mean()),
        "max_abs": float(valid.max()),
        "undefined": int(len(values) - len(valid)),
        "above_limit": int(sum(valid > LIMIT + 1e-12)),
    }


def collect(root, r, split):
    data = paired(root / r, RANDOM / r, split)
    selected = paired(SELECTED / r, RANDOM / r, split)
    return data | {"selected": selected["skip"], "selected_votes": selected["votes"]}


def metrics(d):
    result = measure(d)
    selected = compare(d | {"skip": d["selected"], "votes": d["selected_votes"]})
    result["selected"] = selected["skip"]
    result["selected_changes"] = {k: selected[k] for k in result["random_changes"]}
    return result


def report(root, raw_dir):
    raw = load_split(raw_dir, "train")
    rows = {}
    masks = {}
    blocks = []
    lines = [
        "# Смешанные прямые связи Encoder → Global WTA",
        "",
        "Macro-F1 по пяти классам. У базы нет прямого пути. Остальные варианты используют по 32 прямые связи на нейрон.",
        "",
        "| Отрезок | База | Случайные | Отбор | 16 + 16 | Разница с базой |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def row(name, scores):
        a, b, c, d = [scores[k] for k in MODELS]
        lines.append(
            f"| {name} | {a:.6f} | {b:.6f} | {c:.6f} | {d:.6f} | {d - a:+.6f} |"
        )

    for r in RUNS:
        out = root / r
        log = json.loads((out / "global/training.json").read_text())
        model = json.loads((out / "model.json").read_text())
        if (
            log["fanin"] != 148
            or len(log["epochs"]) != 5
            or model["direct_nonzero"] != 1600
            or not all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"invalid model {r}")
        x, _, _ = inputs(raw, r, "fit", slice(None))
        masks[r] = {
            k: wiring(folder / r, x[:, 592:])
            for k, folder in zip(MODELS[1:], (RANDOM, SELECTED, root))
        }
        if masks[r]["skip"]["undefined"] or masks[r]["skip"]["above_limit"]:
            raise ValueError("invalid correlations")
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = collect(root, r, split)
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            name = f"{r} {split}"
            rows[name] = metrics(d)
            row(name, {k: rows[name][k]["macro_f1"] for k in MODELS})
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    val = metrics(pooled)
    row("Общая val", {k: val[k]["macro_f1"] for k in MODELS})
    tests = [d for name, d in rows.items() if name.endswith("test")]
    means = {k: float(np.mean([d[k]["macro_f1"] for d in tests])) for k in MODELS}
    row("Средний test", means)
    ci = paired_interval(blocks, MODELS)
    lines.extend(
        [
            "",
            "## Скачки на общей валидации",
            "",
            "| Модель | Без голосов | Из них ≥6 °C | ≥3 °C найдено / ложные / пропуски | ≥6 °C найдено / ложные / пропуски |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in zip(MODELS, LABELS):
        a = val[key]
        cells = [
            " / ".join(str(a[t][metric]) for metric in ("tp", "fp", "fn"))
            for t in ("3", "4")
        ]
        lines.append(
            f"| {label} | {a['silent']} | {a['silent_extreme']} | {cells[0]} | {cells[1]} |"
        )
    lines.extend(
        [
            "",
            "## Разница Macro-F1 на общей валидации",
            "",
            "Из результата 16 + 16 вычитаем оценку каждого варианта. Используем парный бутстрэп блоками по 60 окон внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
            "",
            "| Сравнение | Разница | Нижняя граница 95% | Верхняя граница 95% |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, label in zip(MODELS[:-1], LABELS[:-1]):
        lo, hi = ci[k]
        lines.append(
            f"| {label} | {val['skip']['macro_f1'] - val[k]['macro_f1']:+.6f} | {lo:+.6f} | {hi:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Корреляция прямых входов на fit",
            "",
            "В каждом запуске проверены 24 800 пар входов внутри отдельных нейронов. Пары с постоянным каналом исключены из среднего и указаны отдельно. Последний столбец учитывает модуль корреляции больше 0,7.",
            "",
            "| Запуск | Связи | Каналов | Средний модуль | Максимум | Не определена | Выше 0,7 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r, stats in masks.items():
        for k, label in zip(MODELS[1:], LABELS[1:]):
            a = stats[k]
            lines.append(
                f"| {r} | {label} | {a['distinct']} | {a['mean_abs']:.4f} | {a['max_abs']:.6f} | {a['undefined']} | {a['above_limit']} |"
            )
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_mix16.md)"])
    dump(
        root / "comparison.json",
        {
            "by_run": rows,
            "pooled": val,
            "test_mean": means,
            "paired_ci": ci,
            "masks": masks,
            "checked": sum(d["windows"] for d in rows.values()),
        },
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    args = p.parse_args()
    report(args.output, args.raw)
