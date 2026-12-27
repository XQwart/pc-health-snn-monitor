"""Audit direct Resource STDP bounds and pair predictions with export-only controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_encoder_skip import compare
from compare_pair_mix import KEYS, TITLES, audit, metrics, paired
from compare_tree10 import RUNS, paired_interval
from evaluate_hybrid10 import dump, summary
from fixed_mix import DIRECT
from scale_mix import MIX

PAIR = Path("runs/encoder_mix_pair")
NAMES = (*KEYS, "alpha_0.75", "trained")


def verify(out, r):
    ref = MIX / r
    log = json.loads((out / "global/training.json").read_text())
    if (
        log["direct_gain"] != 0.75
        or log["direct_start"] != DIRECT
        or log["fanin"] != 148
        or len(log["epochs"]) != 5
        or not all(
            e["matched_relays"] and e["final_teacher_reset"] and e["direct_changed"]
            for e in log["epochs"]
        )
    ):
        raise ValueError(f"incomplete training {r}")
    np.testing.assert_array_equal(
        np.load(out / "lines.npy"), np.load(ref / "lines.npy")
    )
    with (
        np.load(out / "global/initial.npz") as a,
        np.load(ref / "global/initial.npz") as b,
    ):
        initial = b["weights"]
        initial[DIRECT:] *= 0.75
        np.testing.assert_array_equal(a["weights"], initial)
        np.testing.assert_array_equal(a["head_mask"], b["head_mask"])
    stats = []
    for epoch in range(1, 6):
        name = f"global/epoch{epoch}.npz"
        with np.load(out / name) as a, np.load(ref / name) as b:
            w = a["weights"]
            old = b["weights"]
            direct = np.abs(w[DIRECT:])
            if direct.max() > 0.750001 or np.abs(w[:DIRECT]).max() > 1.000001:
                raise ValueError("weights exceed training limits")
            stats.append(
                {
                    "epoch": epoch,
                    "direct_max": float(direct.max()),
                    "direct_l1_ratio": float(direct.sum() / np.abs(old[DIRECT:]).sum()),
                    "other_changed": int(np.count_nonzero(w[:DIRECT] != old[:DIRECT])),
                }
            )
    model = json.loads((out / "model.json").read_text())
    if model["selected_epoch"] != 1 + int(np.argmax(model["cal_macro"])):
        raise ValueError("incorrect epoch selection")
    return {"selected": model["selected_epoch"], "epochs": stats}


def collect(root, r, split, choice):
    d = paired(PAIR, r, split, choice)
    with np.load(root / r / f"{split}_predictions.npz") as z:
        for k in ("timestamps", "y", "base", "baseline_votes"):
            np.testing.assert_array_equal(d[k], z[k])
        d.update(
            trained=z["skip"],
            trained_votes=z["votes"],
            gain_off=z["off"],
            gain_retuned=z["retuned"],
        )
    return d


def measure(d):
    result = metrics(d)
    current = compare(d | {"skip": d["trained"], "votes": d["trained_votes"]})
    result["trained"] = current["skip"]
    result["trained_changes"] = {k: current[k] for k in result["stable_changes"]}
    for k in ("gain_off", "gain_retuned"):
        result[k] = summary(d[k], d["y"])
    return result


def report(root):
    stats = {}
    rows = {}
    blocks = []
    for r in RUNS:
        stats[r] = verify(root / r, r)
        choice = audit(PAIR, r)
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            d = collect(root, r, split, choice)
            if split == "val" and r.endswith("seed0"):
                blocks.append(d)
            rows[f"{r} {split}"] = measure(d)
    pooled = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if not np.all(np.diff(pooled["timestamps"]) > 0):
        raise ValueError("validation overlap")
    val = measure(pooled)
    tests = [d for name, d in rows.items() if name.endswith("test")]
    means = {
        k: float(np.mean([d[k]["macro_f1"] for d in tests]))
        for k in (*NAMES, "gain_off", "gain_retuned")
    }
    ci = paired_interval(blocks, NAMES)
    lines = [
        "# Ограничение прямых весов во время Resource STDP",
        "",
        "Macro-F1 по пяти классам. Обнаружения и ложные тревоги приведены по общей валидации. Последняя колонка показывает 95%-й интервал разницы Macro-F1 на val между новым обучением и соответствующей строкой. Парный бутстрэп использует 3 000 повторов по блокам из 60 окон внутри каждого отрезка.",
        "",
        "| Модель | Общая val | Средний test | ≥3 °C найдено / ложные | ≥6 °C найдено / ложные | Интервал разницы |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, label in zip(
        NAMES,
        (
            *TITLES,
            "Две α, три блока",
            "α = 0,75 при экспорте",
            "Диапазон ±0,75 при обучении",
        ),
        strict=True,
    ):
        z = val[k]
        interval = f"{ci[k][0]:+.5f} … {ci[k][1]:+.5f}" if k in ci else "—"
        lines.append(
            f"| {label} | {z['macro_f1']:.6f} | {means[k]:.6f} | {z['3']['tp']} / {z['3']['fp']} | {z['4']['tp']} / {z['4']['fp']} | {interval} |"
        )
    lines.extend(
        [
            "",
            "## По отрезкам",
            "",
            "| Отрезок | База | 16 + 16 | α = 0,75 при экспорте | Диапазон ±0,75 при обучении |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, z in rows.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{z[k]['macro_f1']:.6f}"
                for k in ("base", "skip", "alpha_0.75", "trained")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Сила прямого пути до квантования",
            "",
            "Сравнение с исходной головой 16 + 16 на той же эпохе. В последней колонке указано число изменившихся весов от Memory и Hidden из 5 800.",
            "",
            "| Запуск | Эпоха по cal | Максимальный модуль | Отношение сумм модулей прямых весов | Изменились другие веса |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r, s in stats.items():
        e = s["epochs"][s["selected"] - 1]
        lines.append(
            f"| {r} | {s['selected']} | {e['direct_max']:.6f} | {e['direct_l1_ratio']:.3f} | {e['other_changed']} |"
        )
    lines.extend(["", "[Протокол и выводы](../../docs/encoder_mix_train75.md)"])
    dump(
        root / "comparison.json",
        {
            "training": stats,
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
