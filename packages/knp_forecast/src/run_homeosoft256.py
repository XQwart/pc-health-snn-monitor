"""Fit four KNP specialists on the same features as Homeostatic + Global."""

import argparse
import json
import shutil
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_competitive256 import votes
from evaluate_expansion256 import hidden
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_multitick import spike_counts
from evaluate_tree10 import prepare_fold, select
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from predict_hybrid10 import predict
from run_hybrid10 import run
from soft10 import scores, soft_spec
from soft10 import select as fuse
from train_tree10 import NODES
from tree10 import margins, tune_paths

BASE = Path("runs/homeostatic256_full")
MEM = Path("runs/hybrid10_full")
SOFT = Path("runs/soft10_full")


def fit(root, r):
    out, old = root / r, BASE / r
    fold = MEM / out.parent.name
    prepare_fold(fold, out.parent)
    args = ["--source", fold / "ordinal", "--out", out]
    if r == "f60/seed0":
        run("homeostatic256.py", *args, "--seed", 0)
        run("hidden256.py", *args)
        for split in ("fit", "cal", "val", "test"):
            np.testing.assert_array_equal(hidden(out, split), hidden(old, split))
    else:
        out.mkdir()
        for f in [
            *old.glob("*_hidden.npz"),
            old / "features.json",
            old / "expansion.npz",
        ]:
            shutil.copy(f, out)
    for f in old.glob("cal?.npz"):
        shutil.copy(f, out)
    run("expansion256.py", *args, "--seed", int(r[-1]), "--stage", "tree")


def evaluate(root, r, raw_dir):
    out = root / r
    src = MEM / out.parent.name / "ordinal"
    for name in NODES:
        log = json.loads((out / name / "training.json").read_text())
        if not (
            log["from_scratch"]
            and len(log["epochs"]) == 5
            and all(
                e["matched_relays"] and e["final_teacher_reset"] for e in log["epochs"]
            )
        ):
            raise ValueError(f"Incomplete fit {out / name}")
    mem, y = load_data(src, "cal")
    h = hidden(out, "cal")
    x = np.column_stack([mem, h])
    b, u, _, cuts = select(src, out, expansion=h)
    model = json.loads((out / "model.json").read_text())
    global_model = json.loads((BASE / r / "model.json").read_text())
    epoch = global_model["selected_epoch"]
    with np.load(out / f"cal{epoch}.npz") as z:
        w, t = z["weights"], z["thresholds"]
    gains, grid = fuse(votes(x, w, t), margins(x, b, u) >= cuts, y)
    skip_t = np.repeat(global_model["skip_thresholds"], 10)
    skip_diff = margins(mem, b[:336], u)
    skip_cuts = tune_paths(skip_diff, y, cuts)
    skip_gains, _ = fuse(votes(mem, w[:336], skip_t), skip_diff >= skip_cuts, y)
    graph = soft_spec(
        np.column_stack([w, b]), np.r_[t, u], cuts, gains, partitioned=True
    )
    audit = ah.audit_altai_network(graph)
    if not (audit["within_4_unique_weights"] and audit["within_8bit_weights"]):
        raise ValueError("quantization budget exceeded")
    for key in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=13)
    ah.save_altai_spec(graph, out / "soft.npz")
    model.update(
        audit=audit,
        gains=gains,
        cal_macro=max(grid),
        global_epoch=epoch,
        global_source=str(BASE / r),
        skip_gains=skip_gains,
        skip_thresholds=skip_t.tolist(),
        skip_cuts=skip_cuts.tolist(),
    )
    dump(out / "model.json", model)
    results = {}
    for split in ["val"] + (["test"] if r.startswith("f60") else []):
        m, y = load_data(src, split)
        if split == "val":
            n = temporal_stop(src)
            m, y = m[:n], y[:n]
        x = np.column_stack([m, hidden(out, split)])
        with np.load(src / f"{split}_events.npz") as z:
            ts = z["timestamps"][: len(y)]
        v = votes(x, w, t)
        counts = spike_counts(x.astype(np.int32) @ b, u, TICKS)
        bits = margins(x, b, u) >= cuts
        ref = scores(v, bits, gains).argmax(1)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = json.loads((src / "run.json").read_text())["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(raw.timestamps[rows], ts)
            target = json.loads((src / "target_definition.json").read_text())
            cols = [raw.metrics.index(k) for k in target["temperature_metrics"]]
            delta = raw.deltas[rows][:, cols].mean(1)
            np.testing.assert_array_equal(np.digitize(delta, target["thresholds_c"]), y)
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(ah.load_altai_spec(out / "soft.npz"), x)
        np.testing.assert_array_equal(pred, ref)
        diff = margins(m, b[:336], u)
        predictions = {
            "homeosoft": pred,
            "zero_hidden": scores(votes(m, w[:336], t), diff >= cuts, gains).argmax(1),
            "retuned": scores(
                votes(m, w[:336], skip_t), diff >= skip_cuts, skip_gains
            ).argmax(1),
        }
        file = f"{split}_predictions.npz"
        for folder, key in [(BASE, "global_wta"), (SOFT, "soft")]:
            with np.load(folder / r / file) as z:
                np.testing.assert_array_equal(z["timestamps"], ts)
                np.testing.assert_array_equal(z["y"], y)
                if folder == BASE:
                    np.testing.assert_array_equal(z["votes"], v)
                predictions[key] = z[key]
        silent = (v.sum(1) == 0) & (counts.sum(1) == 0)
        np.savez_compressed(
            out / file,
            timestamps=ts,
            y=y,
            votes=v,
            bits=bits,
            silent=silent,
            **predictions,
        )
        results[split] = {k: summary(p, y) for k, p in predictions.items()}
        results[split].update(
            checked=len(y),
            raw_windows=len(y) if raw_dir else 0,
            mismatches=0,
            silent=int(silent.sum()),
        )
        dump(out / "metrics.json", results)
        print(r, split, results[split]["homeosoft"]["macro_f1"], flush=True)


def compare(root):
    keys = ["global_wta", "soft", "zero_hidden", "retuned", "homeosoft"]
    rows, folds = {}, []
    for r in RUNS:
        for split in ["val"] + (["test"] if r.startswith("f60") else []):
            with np.load(root / r / f"{split}_predictions.npz") as z:
                data = dict(z)
            if r.endswith("seed0") and split == "val":
                folds.append(data)
            rows[f"{r} {split}"] = {
                k: summary(data[k], data["y"])["macro_f1"] for k in keys
            }
    joined = {k: np.concatenate([d[k] for d in folds]) for k in folds[0]}
    if not np.all(np.diff(joined["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    pooled = {k: summary(joined[k], joined["y"]) for k in keys}
    rows["f40–60 seed0 val"] = {k: pooled[k]["macro_f1"] for k in keys}
    for split in ["val", "test"]:
        rows[f"f60 mean {split}"] = {
            k: float(np.mean([rows[f"f60/seed{i} {split}"][k] for i in range(3)]))
            for k in keys
        }
    ci = paired_interval(folds, keys)
    quiet = int(joined["silent"].sum())
    mask = joined["votes"].sum(1) == 0
    global_quiet = int(mask.sum())
    changed = mask & (joined["homeosoft"] != joined["global_wta"])
    corrected = int((changed & (joined["homeosoft"] == joined["y"])).sum())
    lost = int((changed & (joined["global_wta"] == joined["y"])).sum())
    dump(
        root / "comparison.json",
        {
            "rows": rows,
            "pooled": pooled,
            "intervals": ci,
            "silent": quiet,
            "global_silent": global_quiet,
            "on_global_silence": {
                "changed": int(changed.sum()),
                "corrected": corrected,
                "lost": lost,
            },
            "windows": len(joined["y"]),
        },
    )
    lines = [
        "# Homeostatic Competitive Hidden + Soft Hierarchical WTA",
        "",
        "Прогноз изменения средней температуры 32 ядер CPU за одну минуту. Пять классов разделены порогами 0,5, 1,5, 3 и 6 °C.",
        "",
        "## Macro-F1",
        "",
        "| Отрезок | Hidden + Global | Soft без Hidden | Hidden отключён | Отключён с калибровкой | Hidden + Soft |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[k]:.4f}" for k in keys) + " |")
    lines += [
        "",
        "Основное сравнение объединяет непересекающиеся отрезки валидации seed 0. Строки mean усредняют три запуска на одних окнах.",
        "Soft без Hidden обучена отдельно. В двух следующих столбцах обнулены выходы скрытого слоя новой модели. При повторной калибровке заново подобраны пороги Global, границы дерева и коэффициенты объединения. Веса и пороги нейронов дерева сохранены.",
        "",
        "## Разность Macro-F1 на объединённой валидации",
        "",
        "Из результата новой модели вычтен результат каждой альтернативы. Парный блочный бутстрэп использует 3 000 повторов и блоки по 60 минут внутри каждого отрезка. Интервалы учитывают вариацию окон при фиксированных моделях.",
        "",
    ]
    for k, (lo, hi) in ci.items():
        delta = pooled["homeosoft"]["macro_f1"] - pooled[k]["macro_f1"]
        lines.append(f"- {k}  {delta:+.4f}  (95% ДИ от {lo:+.4f} до {hi:+.4f})")
    lines += [
        "",
        "## Активность и скачки на валидации",
        "",
        f"Из {len(joined['y'])} окон в {global_quiet} молчали все 50 нейронов Global, в {quiet} молчали все 130 нейронов обеих ветвей. Итоговый граф всегда выбирает один класс.",
        "",
        f"При молчании Global новая голова изменила {changed.sum()} решений. Число исправленных ошибок составило {corrected}, число потерянных верных ответов — {lost}.",
        "",
        "| Модель | ≥3 °C найдено | Ложные тревоги | ≥6 °C найдено | Ложные тревоги |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, p in pooled.items():
        lines.append(
            f"| {k} | "
            + " | ".join(
                f"{d['tp']}/{d['tp'] + d['fn']} | {d['fp']}" for d in (p["3"], p["4"])
            )
            + " |"
        )
    lines += [
        "",
        "Тест по времени предшествует обучению и уже использовался при сравнении архитектур. Результаты исследовательские.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--raw", type=Path, help="Directory with train and test parquet files"
    )
    parser.add_argument(
        "--stage", choices=["all", "evaluate", "compare"], default="all"
    )
    args = parser.parse_args()
    if args.stage == "all":
        args.output.mkdir(parents=True, exist_ok=False)
    for r in RUNS:
        if args.stage == "all":
            fit(args.output, r)
        if args.stage != "compare":
            evaluate(args.output, r, args.raw)
    compare(args.output)
