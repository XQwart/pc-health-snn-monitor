"""Joint calibration of a five-class spiking WTA and four binary specialists."""

import argparse
import json
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS, paired_interval
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_multitick import spike_counts
from evaluate_tree10 import prepare_fold
from export_native_altai import quantize_head_weights
from forecast_data import load_split
from hybrid10 import TICKS, infer
from multitick_head import load_data
from predict_hybrid10 import predict
from soft10 import scores, select, soft_spec
from train_hybrid10 import train_population
from train_tree10 import NODES, train
from tree10 import margins, tune_paths

MEM = Path("runs/hybrid10_full")
TREE = Path("runs/tree10_full")
SOFT = Path("runs/soft10_full")
PREV = Path("runs/homeosoft256_full")
REPEAT = "f60/seed0"


def macro(pred, y):
    cm = np.bincount(y.astype(int) * 5 + pred, minlength=25).reshape(5, 5)
    return float((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())


def calibrate(x, y, w, initial, diff, cuts, gains):
    """Two sweeps. Keep the existing operating point on ties."""
    t = initial.copy()
    current = (x.astype(np.int32) @ w).reshape(-1, 5, 10)
    cap = 176 * np.abs(w).max(0).reshape(5, 10).min(1)
    v = votes(x, w, t)
    history = [macro(scores(v, diff >= cuts, gains).argmax(1), y)]
    for _ in range(2):
        cuts = tune_paths(
            diff, y, cuts, decoder=lambda bits, g=gains: scores(v, bits, g).argmax(1)
        )
        bits = diff >= cuts
        best = macro(scores(v, bits, gains).argmax(1), y)
        for j in range(5):
            values = np.unique(np.maximum(current[:, j], 0))
            grid = np.unique(
                np.clip(np.outer(values, np.arange(1, TICKS + 1)) + 1, 1, cap[j])
            )
            for trial in grid[np.unique(np.linspace(0, len(grid) - 1, 64).astype(int))]:
                v[:, j] = spike_counts(current[:, j], trial, TICKS).sum(1)
                f1 = macro(scores(v, bits, gains).argmax(1), y)
                if f1 > best + 1e-12:
                    best = f1
                    t[10 * j : 10 * j + 10] = trial
            v[:, j] = spike_counts(current[:, j], t[10 * j], TICKS).sum(1)
        candidate, grid_scores = select(v, bits, y)
        if max(grid_scores) > best + 1e-12:
            gains = candidate
        history.append(macro(scores(v, bits, gains).argmax(1), y))
        if history[-1] <= history[-2]:
            break
    return t, cuts, gains, history


def repeat_fit(src, out):
    train_population(src, out / "global", 0, 5, *load_data(src, "fit"), 5)
    train(src, out, 0)


def verify_fit(out):
    for name in ("global", *NODES):
        old = MEM / REPEAT if name == "global" else TREE / REPEAT / name
        log = json.loads((out / name / "training.json").read_text())
        if not (
            log["from_scratch"]
            and len(log["epochs"]) == 5
            and all(
                e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
                for e in log["epochs"]
            )
        ):
            raise ValueError(f"Incomplete fit in {out / name}")
        for i in range(1, 6):
            file = f"epoch{i}.npz"
            with np.load(old / file) as a, np.load(out / name / file) as b:
                np.testing.assert_array_equal(a["weights"], b["weights"])


def quantized(folder, epoch):
    with (
        np.load(folder / "initial.npz") as a,
        np.load(folder / f"epoch{epoch}.npz") as z,
    ):
        return quantize_head_weights(z["weights"], head_mask=a["head_mask"])[0]


def build(root, r):
    out = root / r
    src = (MEM / r).parent / "ordinal"
    base = json.loads((SOFT / r / "model.json").read_text())
    epoch = base["wta_epoch"]
    with (
        np.load(MEM / r / f"cal{epoch}.npz") as z,
        np.load(TREE / r / "parameters.npz") as p,
    ):
        w, t, b, u, cuts = (
            z["weights"],
            z["thresholds"],
            p["weights"],
            p["thresholds"],
            p["cuts"],
        )
    if r == REPEAT:
        verify_fit(out)
        tree = json.loads((TREE / r / "model.json").read_text())
        w = quantized(out / "global", epoch)
        b = np.column_stack(
            [quantized(out / name, tree["nodes"][name]["epoch"]) for name in NODES]
        )
    x, y = load_data(src, "cal")
    diff = margins(x, b, u)
    t, cuts, gains, history = calibrate(x, y, w, t, diff, cuts, base["gains"])
    np.testing.assert_allclose(history[0], base["cal_macro"], rtol=0, atol=1e-12)
    graph = soft_spec(np.column_stack([w, b]), np.r_[t, u], cuts, gains)
    audit = ah.audit_altai_network(graph)
    if not (audit["within_4_unique_weights"] and audit["within_8bit_weights"]):
        raise ValueError("invalid quantization")
    for key in ["latency_ms_at_2000hz", "estimated_power_mw_upper_bound"]:
        audit.pop(key, None)
    audit.update(ticks_per_forecast=11, decision_delay_from_first_input=13)
    ah.save_altai_spec(graph, out / "soft.npz")
    np.savez_compressed(out / "parameters.npz", w=w, t=t, b=b, u=u, cuts=cuts)
    dump(
        out / "model.json",
        {
            "gains": gains,
            "cal_macro": history,
            "wta_epoch": epoch,
            "retrained_and_verified": r == REPEAT,
            "baseline": str(SOFT / r),
            "audit": audit,
            "physical_altai_checked": False,
        },
    )
    print(r, "cal", history, flush=True)


def evaluate(root, r, raw_dir):
    out = root / r
    src = (MEM / r).parent / "ordinal"
    gains = json.loads((out / "model.json").read_text())["gains"]
    with np.load(out / "parameters.npz") as p:
        w, t, b, u, cuts = [p[k] for k in ("w", "t", "b", "u", "cuts")]
    results = {}
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        x, y = load_data(src, split)
        if split == "val":
            n = temporal_stop(src)
            x, y = x[:n], y[:n]
        with np.load(src / f"{split}_events.npz") as z:
            ts = z["timestamps"][: len(y)]
        v = votes(x, w, t)
        bits = margins(x, b, u) >= cuts
        ref = scores(v, bits, gains).argmax(1)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = json.loads((src / "run.json").read_text())["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(raw.timestamps[rows], ts)
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(ah.load_altai_spec(out / "soft.npz"), x)
        np.testing.assert_array_equal(pred, ref)
        file = f"{split}_predictions.npz"
        with np.load(PREV / r / file) as z:
            for k, a in [("timestamps", ts), ("y", y)]:
                np.testing.assert_array_equal(z[k], a)
            data = {k: z[k] for k in KEYS[:-1]}
        data["joint"] = pred
        np.savez_compressed(out / file, timestamps=ts, y=y, votes=v, bits=bits, **data)
        results[split] = {k: summary(a, y) for k, a in data.items()}
        results[split].update(
            checked=len(y), raw_windows=len(y) if raw_dir else 0, mismatches=0
        )
        dump(out / "metrics.json", results)
        print(r, split, results[split]["joint"]["macro_f1"], flush=True)


KEYS = ["soft", "homeosoft", "retuned", "joint"]


def compare(root):
    folds, rows, cal = [], {}, {}
    checked = raw = 0
    for r in RUNS:
        model = json.loads((root / r / "model.json").read_text())
        cal[r] = model["cal_macro"]
        metrics = json.loads((root / r / "metrics.json").read_text())
        for split in ["val", "test"] if r.startswith("f60") else ["val"]:
            with np.load(root / r / f"{split}_predictions.npz") as z:
                data = dict(z)
            if r in RUNS[:3] and split == "val":
                folds.append(data)
            checked += metrics[split]["checked"]
            raw += metrics[split]["raw_windows"]
            rows[f"{r} {split}"] = {k: macro(data[k], data["y"]) for k in KEYS}
    joined = {k: np.concatenate([d[k] for d in folds]) for k in folds[0]}
    if not np.all(np.diff(joined["timestamps"]) > 0):
        raise ValueError("overlapping validation windows")
    pooled = {k: summary(joined[k], joined["y"]) for k in KEYS}
    rows["f40–60 seed0 val"] = {k: pooled[k]["macro_f1"] for k in KEYS}
    for split in ["val", "test"]:
        rows[f"f60 mean {split}"] = {
            k: float(np.mean([rows[f"{r} {split}"][k] for r in RUNS[2:]])) for k in KEYS
        }
    ci = paired_interval(folds, KEYS)
    dump(
        root / "comparison.json",
        {
            "rows": rows,
            "pooled": pooled,
            "calibration": cal,
            "intervals": ci,
            "checked": checked,
            "raw_windows": raw,
        },
    )
    names = ["Soft", "Hidden + Soft", "Hidden отключён с калибровкой", "Joint Soft"]
    lines = [
        "# Joint Soft Hierarchical WTA",
        "",
        "На входе головы только 336 нейронов памяти. Вариант Joint Soft подбирает границы четырёх бинарных групп, пять порогов WTA и коэффициенты голосования по итоговой Macro-F1 на калибровке. В исходной Soft пороги WTA и границы дерева настраивались до объединения голосов.",
        "",
        "## Macro-F1 по пяти классам нагрева CPU на следующей минуте",
        "",
        "| Отрезок | " + " | ".join(names) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, row in rows.items():
        lines.append(f"| {label} | " + " | ".join(f"{row[k]:.4f}" for k in KEYS) + " |")
    lines += [
        "",
        "Строка f40–60 объединяет 6 682 непересекающихся окна seed 0. Строки mean усредняют три запуска на одних окнах. Два средних столбца взяты из предыдущего эксперимента. В третьем столбце скрытый слой участвовал в обучении, затем его отключили и повторили калибровку.",
        "",
        "## Изменение на объединённой валидации",
        "",
        "Разность с каждой базовой моделью и приближённый 95%-й интервал парного бутстрэпа по блокам из 60 минут внутри каждого отрезка, 3 000 повторов при фиксированных моделях.",
        "",
    ]
    for k, name in zip(KEYS[:-1], names[:-1]):
        lo, hi = ci[k]
        delta = pooled["joint"]["macro_f1"] - pooled[k]["macro_f1"]
        lines.append(
            f"- Joint Soft минус {name}  {delta:+.4f} (от {lo:+.4f} до {hi:+.4f})"
        )
    lines += [
        "",
        "## Скачки на валидации",
        "",
        "| Модель | ≥3 °C найдено | Ложные тревоги | ≥6 °C найдено | Ложные тревоги |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, name in zip(KEYS, names):
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{d['tp']}/{d['tp'] + d['fn']} | {d['fp']}"
                for d in (pooled[k]["3"], pooled[k]["4"])
            )
            + " |"
        )
    lines += [
        "",
        "## Калибровка и перенос на валидацию",
        "",
        "| Запуск | До | После | Δ валидации |",
        "|---|---:|---:|---:|",
    ]
    for r, h in cal.items():
        row = rows[f"{r} val"]
        lines.append(
            f"| {r} | {h[0]:.4f} | {h[-1]:.4f} | {row['joint'] - row['soft']:+.4f} |"
        )
    lines += [
        "",
        f"Проверено {checked} прогнозов с учётом повторов по seed, из них {raw} от сырой телеметрии. Все решения KNP совпали с расчётом по спайкам памяти.",
        "",
        "Тест по времени предшествует обучению и использовался ранее. Для независимой проверки нужен новый временной отрезок.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    root = args.output
    if not args.compare_only:
        root.mkdir(parents=True, exist_ok=False)
        for r in RUNS:
            out = root / r
            fold = (MEM / r).parent
            prepare_fold(fold, out.parent)
            out.mkdir()
            if r == REPEAT:
                repeat_fit(fold / "ordinal", out)
            build(root, r)
            evaluate(root, r, args.raw)
    compare(root)


if __name__ == "__main__":
    main()
