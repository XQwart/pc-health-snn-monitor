"""Paired comparison of Global, uniform skip and fit-ranked skip."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_tree10 import RUNS, paired_interval
from encoder_skip import FANIN, encoder
from evaluate_hybrid10 import dump
from select_encoder_skip import POOL, RANDOM

MODELS = ("base", "random", "skip")
LABELS = ("База", "Случайные", "Отбор на fit")


def paired(folder, reference, split):
    file = f"{split}_predictions.npz"
    with np.load(folder / file) as z, np.load(reference / file) as old:
        for key in ("timestamps", "y", "base", "baseline_votes"):
            np.testing.assert_array_equal(z[key], old[key])
        return dict(z) | {"random": old["skip"], "random_votes": old["votes"]}


def measure(data):
    result = compare(data)
    other = compare(data | {"skip": data["random"], "votes": data["random_votes"]})
    result["random"] = other["skip"]
    result["random_changes"] = {
        k: other[k]
        for k in (
            "recovered_silent",
            "recovered_active",
            "lost",
            "false_on_silent",
            "changed",
        )
    }
    return result


def audit(folder, fold):
    log = json.loads((folder / "global/training.json").read_text())
    if (
        log["fanin"] != 116 + FANIN
        or len(log["epochs"]) != 5
        or not all(
            e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
            for e in log["epochs"]
        )
    ):
        raise ValueError(f"Incomplete training {folder}")
    labels = encoder(fold).labels()
    lines = np.load(folder / "lines.npy")
    with (
        np.load(folder / "selection.npz") as z,
        np.load(folder / "global/initial.npz") as init,
    ):
        pools = z["pools"]
        mask = init["head_mask"][592:]
        np.testing.assert_array_equal(mask.sum(0), np.full(50, FANIN))
        if pools.shape != (5, POOL) or len(np.unique(lines)) != len(lines):
            raise ValueError("invalid ranking")
        for j in range(50):
            if not np.isin(lines[mask[:, j]], pools[j // 10]).all():
                raise ValueError("direct connection outside selected pool")
        return {
            "distinct": len(lines),
            "top_by_class": [
                [
                    {"id": int(i), "label": labels[i], "bits": float(z["scores"][c, i])}
                    for i in pool[:10]
                ]
                for c, pool in enumerate(pools)
            ],
        }


def report(root):
    runs = {}
    ranking = {}
    blocks = []
    lines = [
        "# Отбор 32 прямых связей на нейрон по взаимной информации",
        "",
        "Macro-F1 по пяти классам. Разницы считаются от результата модели с отбором на fit.",
        "",
        "| Отрезок | База | Случайные | Отбор | Отбор − база | Отбор − случайные |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def row(name, scores):
        a, b, c = [scores[k] for k in MODELS]
        lines.append(
            f"| {name} | {a:.6f} | {b:.6f} | {c:.6f} | {c - a:+.6f} | {c - b:+.6f} |"
        )

    for r in RUNS:
        ranking[r] = audit(root / r, r.split("/")[0])
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = paired(root / r, RANDOM / r, split)
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            name = f"{r} {split}"
            runs[name] = measure(d)
            row(name, {k: runs[name][k]["macro_f1"] for k in MODELS})
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    val = measure(pooled)
    row("Общая val", {k: val[k]["macro_f1"] for k in MODELS})
    test = [d for name, d in runs.items() if name.endswith("test")]
    means = {k: float(np.mean([d[k]["macro_f1"] for d in test])) for k in MODELS}
    row("Средний test", means)
    ci = paired_interval(blocks, MODELS)
    lines.extend(
        [
            "",
            "95%-е интервалы разницы Macro-F1 на общей валидации получены парным бутстрэпом по блокам из 60 окон внутри каждого отрезка, 3 000 повторов. Модели фиксированы.",
            "",
        ]
    )
    for key, label in zip(MODELS[:2], LABELS[:2]):
        lo, hi = ci[key]
        lines.append(f"- Отбор минус «{label}» от {lo:+.5f} до {hi:+.5f}.")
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
            "## Самые информативные каналы для скачков от 6 °C на fit",
            "",
            "Для каждого отрезка приведены первые пять каналов по взаимной информации в битах. Округление порогов в названиях может скрывать разницу между каналами. Номера соответствуют кодировщику отрезка.",
            "",
        ]
    )
    for r in RUNS[:3]:
        top = ranking[r]["top_by_class"][4][:5]
        lines.append(
            f"- {r[:3]} — "
            + ", ".join(f"`{z['label']}` (№{z['id']}, {z['bits']:.5f})" for z in top)
        )
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_selected32.md)"])
    dump(
        root / "comparison.json",
        {
            "by_run": runs,
            "pooled": val,
            "test_mean": means,
            "paired_ci": ci,
            "ranking": ranking,
            "checked": sum(d["windows"] for d in runs.values()),
        },
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args().output)
