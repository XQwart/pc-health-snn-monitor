"""Calibrate a frozen binary heating expert only for silent Global windows."""

from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_tree10 import RUNS
from evaluate_competitive256 import graph_spec as global_graph
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_multitick import spike_counts
from hybrid10 import TICKS, infer
from run_soft_joint import quantized
from run_specialist_wta import BASE, features
from single_specialist import CONTROL, audit_graph, macro, margin
from specialist_wta import frozen

OFF = 101  # ten cells times ten ticks, plus one


def route(v, diff, gate):
    p = v.argmax(1)
    p[(v.sum(1) == 0) & (diff >= gate)] = 4
    return p


def graph_spec(w, t, gate):
    graph = global_graph(w, t)
    pop = ah.AltAIPopulationSpec
    graph.populations.extend(
        [
            pop("active", 1, 1, 0),
            pop("silent", 1, 1, 1),
            pop("alarm", 1, 1, 1 - gate),
            pop("paths", 6, [1] * 5 + [2], 0),
            pop("final", 5, 1, 0),
        ]
    )

    def connect(name, src, dst, edges, delay=1):
        graph.projections.append(
            ah.AltAIProjectionSpec(name, src, dst, *np.array(edges).T, delay=delay)
        )

    for delay in range(1, TICKS + 1):
        connect(
            f"activity_{delay}", "head", "active", [(i, 0, 1) for i in range(50)], delay
        )
        connect(
            f"margin_{delay}",
            "head",
            "alarm",
            [(i, 0, 1 if i >= 60 else -1) for i in range(50, 70)],
            delay + 1,
        )
    connect("invert", "active", "silent", [(0, 0, -1)])
    # At winner time only silence AND alarm can suppress the default zero.
    connect(
        "original", "winner", "paths", [(0, 0, 2)] + [(i, i, 1) for i in range(1, 5)]
    )
    for name in ("silent", "alarm"):
        connect(name + "_gate", name, "paths", [(0, 0, -1), (0, 5, 1)])
    connect("merge", "paths", "final", [(i, min(i, 4), 1) for i in range(6)])
    graph.output_pop = "final"
    graph.output_delay_ticks = 5
    return graph


def table(current, weights):
    cap = 176 * int(np.abs(weights).max(0).min())
    grid = np.unique(
        np.clip(
            np.outer(np.unique(np.maximum(current, 0)), np.arange(1, TICKS + 1)) + 1,
            1,
            cap,
        )
    )
    for t in grid[np.unique(np.linspace(0, len(grid) - 1, 16).astype(int))]:
        yield int(t), spike_counts(current, t, TICKS).sum(1)


def tune(folder, x, y, v):
    silent = v.sum(1) == 0
    base = v.argmax(1)
    budget = len(y) // 1000
    best = (macro(y, base), 0, OFF)
    choice = (1, 1, 1, OFF)
    for epoch in range(1, 6):
        w = quantized(folder, epoch)
        if not silent.any():
            break
        currents = x[silent].astype(np.int32) @ w
        left, right = [
            list(table(c, b)) for c, b in zip(np.hsplit(currents, 2), np.hsplit(w, 2))
        ]
        pos = y[silent] == 4
        for a, neg in left:
            for b, positive in right:
                d = positive - neg
                # A useful cut must include at least one new true positive.
                for cut in np.unique(d[pos]):
                    fp = int(np.sum((d >= cut) & ~pos))
                    if fp > budget:
                        continue
                    p = base.copy()
                    p[silent] = np.where(d >= cut, 4, 0)
                    rank = (macro(y, p), -fp, int(cut))
                    if rank > best:
                        best = rank
                        choice = (epoch, a, b, int(cut))
    return choice


def support(y, v):
    s = v.sum(1) == 0
    return {
        "windows": len(y),
        "positive": int(sum(y == 4)),
        "silent": int(sum(s)),
        "silent_positive": int(sum(s & (y == 4))),
    }


def compare(y, v, p):
    base = v.argmax(1)
    return dict(
        global_wta=summary(base, y),
        recovery=summary(p, y),
        **support(y, v),
        recovered=int(sum((p != base) & (y == 4))),
        extra_fp=int(sum((p != base) & (y != 4))),
    )


def run(root, r):
    out = root / r
    out.mkdir(parents=True)
    w, t = frozen(r)
    folder = CONTROL / r / "extreme"
    info = {}
    for split in ("fit", "cal"):
        x, y = features(out, split)
        v = votes(x, w, t)
        info[split] = support(y, v)
    epoch, a, b, gate = tune(folder, x, y, v)
    weights = quantized(folder, epoch)
    thresholds = np.repeat([a, b], 10)
    graph = graph_spec(np.column_stack([w, weights]), np.r_[t, thresholds], gate)
    info.update(
        source=str(folder),
        epoch=epoch,
        thresholds=[a, b],
        gate=gate,
        audit=audit_graph(graph),
    )
    ah.save_altai_spec(graph, out / "specialist.npz")
    graph = ah.load_altai_spec(out / "specialist.npz")
    results = {}
    for split in ["cal", "val"] + (["test"] if r.startswith("f60") else []):
        x, y = features(out, split)
        v = votes(x, w, t)
        d = margin(x, weights, thresholds)
        p = route(v, d, gate)
        if split != "cal":
            with np.load(BASE / r / f"{split}_predictions.npz") as old:
                np.testing.assert_array_equal(y, old["y"])
                np.testing.assert_array_equal(v, old["votes"])
                np.testing.assert_array_equal(v.argmax(1), old["global_wta"])
                timestamps = old["timestamps"]
        np.testing.assert_array_equal(infer(graph, x), p)
        if split != "cal":
            np.savez_compressed(
                out / f"{split}_predictions.npz",
                y=y,
                votes=v,
                pred=p,
                margin=d,
                timestamps=timestamps,
            )
        results[split] = compare(y, v, p)
        print(
            r,
            split,
            gate,
            results[split]["recovered"],
            results[split]["extra_fp"],
            flush=True,
        )
    dump(out / "model.json", info)
    dump(out / "metrics.json", results)
    return results


def report(root):
    import json

    results = {r: json.loads((root / r / "metrics.json").read_text()) for r in RUNS}
    parts = []
    lines = [
        "# Silence Recovery",
        "",
        "Сравнение со спайковой Global WTA на тех же окнах. Порог 101 отключает эксперта. В колонках ΔTP и ΔFP учитываются скачки от 6 °C.",
        "",
        "| База | Порог | Скачки в тишине fit / cal | Отрезок | Global Macro-F1 | С экспертом | ΔTP | ΔFP |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]

    def row(r, gate, support, split, z):
        lines.append(
            f"| {r} | {gate} | {support} | {split} | {z['global_wta']['macro_f1']:.6f} | {z['recovery']['macro_f1']:.6f} | {z['recovered']} | {z['extra_fp']} |"
        )

    for r, metrics in results.items():
        model = json.loads((root / r / "model.json").read_text())
        for split, z in metrics.items():
            row(
                r,
                model["gate"],
                f"{model['fit']['silent_positive']} / {model['cal']['silent_positive']}",
                split,
                z,
            )
        if r.endswith("/seed0"):
            with np.load(root / r / "val_predictions.npz") as data:
                parts.append(
                    tuple(data[k] for k in ("y", "votes", "pred", "timestamps"))
                )
    y, v, p, ts = map(np.concatenate, zip(*parts))
    if not np.all(ts[1:] > ts[:-1]):
        raise ValueError("Overlapping or unordered validation windows")
    pooled = compare(y, v, p)
    row("seed0", "—", "—", "общая val", pooled)
    tests = [m["test"] for m in results.values() if "test" in m]
    means = {
        key: float(np.mean([t[key]["macro_f1"] for t in tests]))
        for key in ("global_wta", "recovery")
    }
    checked = sum(
        z["windows"] for metrics in results.values() for z in metrics.values()
    )
    lines.extend(
        [
            "",
            f"Средний Macro-F1 на тесте по трём seed изменился с {means['global_wta']:.6f} до {means['recovery']:.6f}. Три запуска используют одни и те же 4 531 окно.",
            "",
            f"Прямой расчёт и граф KNP совпали на {checked} прогнозах cal, val и test, включая повторные оценки одних окон с разными моделями. Входом служили сохранённые спайки памяти и Hidden.",
            "",
            "[Протокол и выводы](../../docs/silence_recovery.md)",
        ]
    )
    dump(
        root / "comparison.json",
        {
            "runs": results,
            "pooled": pooled,
            "test_mean_macro": means,
            "knp_checked": checked,
        },
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.output.mkdir(parents=True)
        for r in RUNS:
            run(args.output, r)
    report(args.output)
