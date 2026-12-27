"""Paired validation and historical test for a 32-synapse encoder bypass."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary

KEYS = ("base", "skip", "off", "retuned")


def compare(d):
    y = d["y"]
    result = {k: summary(d[k], y) for k in KEYS}
    for model, key in [("base", "baseline_votes"), ("skip", "votes")]:
        silent = d[key].sum(1) == 0
        np.testing.assert_array_equal(d[key].argmax(1), d[model])
        result[model].update(
            silent=int(silent.sum()), silent_extreme=int(sum(silent & (y == 4)))
        )
    old_silent = d["baseline_votes"].sum(1) == 0
    extreme = y == 4
    before = d["base"] == 4
    after = d["skip"] == 4
    result.update(
        windows=len(y),
        recovered_silent=int(sum(old_silent & extreme & after)),
        recovered_active=int(sum(~old_silent & extreme & ~before & after)),
        lost=int(sum(before & extreme & ~after)),
        false_on_silent=int(sum(old_silent & ~extreme & after)),
        changed=int(sum(d["base"] != d["skip"])),
    )
    return result


def report(root):
    data = {}
    rows = {}
    lines = [
        "# Разреженные связи Encoder → Global WTA",
        "",
        "Macro-F1 по пяти классам. В двух последних колонках у новой головы отключён прямой путь. Сначала сохранены пороги, затем они заново подобраны на cal.",
        "",
        "| Отрезок | База | +32 связи | Разница | Без пути | Без пути, новые пороги |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def row(name, scores):
        a, b, c, d = [scores[k] for k in KEYS]
        lines.append(
            f"| {name} | {a:.6f} | {b:.6f} | {b - a:+.6f} | {c:.6f} | {d:.6f} |"
        )

    for r in RUNS:
        out = root / r
        log = json.loads((out / "global/training.json").read_text())
        if (
            len(log["epochs"]) != 5
            or log["fanin"] != 148
            or not all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"Incomplete training in {out}")
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            key = f"{r} {split}"
            with np.load(out / f"{split}_predictions.npz") as z:
                data[key] = dict(z)
            rows[key] = compare(data[key])
            row(key, {k: rows[key][k]["macro_f1"] for k in KEYS})
    blocks = [data[f"{fold}/seed0 val"] for fold in ("f40", "f50", "f60")]
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("validation overlap")
    val = compare(pooled)
    row("Общая val", {k: val[k]["macro_f1"] for k in KEYS})
    test = [z for name, z in rows.items() if name.endswith("test")]
    means = {k: float(np.mean([z[k]["macro_f1"] for z in test])) for k in KEYS}
    row("Средний test", means)
    ci = paired_interval(blocks, ["base", "skip"])["base"]
    lines.extend(
        [
            "",
            f"Парный блочный бутстрэп разницы Macro-F1 на общей валидации дал 95%-й интервал от {ci[0]:+.5f} до {ci[1]:+.5f}. Выборка из 3 000 повторов по блокам из 60 окон внутри каждого отрезка учитывает вариацию окон при фиксированных моделях.",
            "",
            "## Скачки на общей валидации",
            "",
            "| Модель | Без голосов | Из них ≥6 °C | ≥3 °C найдено / ложные / пропуски | ≥6 °C найдено / ложные / пропуски |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, label in [("base", "База"), ("skip", "+32 связи")]:
        a = val[k]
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
            f"В окнах, где база молчала, новая модель обнаружила {val['recovered_silent']} из {val['base']['silent_extreme']} скачков от 6 °C и дала {val['false_on_silent']} ложных тревог этого уровня. Число новых обнаружений в активных окнах базы составило {val['recovered_active']}. Число потерянных обнаружений составило {val['lost']}.",
            "",
            "Тест предшествует обучению. Три инициализации используют одни и те же тестовые окна. [Протокол и выводы](../../docs/encoder_skip32.md)",
        ]
    )
    dump(
        root / "comparison.json",
        {
            "by_run": rows,
            "pooled": val,
            "test_mean": means,
            "paired_ci": ci,
            "checked": sum(d["windows"] for d in rows.values()),
        },
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args().output)
