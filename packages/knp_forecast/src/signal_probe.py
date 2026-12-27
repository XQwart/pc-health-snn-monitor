"""Chronological diagnostic readouts for rare heating events, never used for inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_homeostatic_inputs import bounds, targets
from evaluate_multitick import spike_counts
from forecast_data import load_split
from hybrid10 import TICKS
from run_specialist_wta import BASE, features
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from specialist_wta import frozen
from telemetry_encoder import TelemetryEncoder

FOLDS = ("f40", "f50", "f60")
SPLITS = ("fit", "cal", "val")


def lag(x, k):
    result = np.zeros_like(x)
    result[k:] = x[:-k]
    return result


def stages(raw, fold, split):
    out = BASE / fold / "seed0"
    start, end = bounds(fold, raw.rows, 0)[split]
    x, y = features(out, split)
    values = raw.values[start : end - 1]
    ts = raw.timestamps[start : end - 1]
    np.testing.assert_array_equal(targets(raw.values[start:end], raw.metrics), y)
    enc = TelemetryEncoder.from_dict(
        json.loads((out.parent / "ordinal/encoder.json").read_text())
    )
    assert tuple(c.name for c in enc.codes) == raw.metrics
    spikes = np.zeros((len(y), enc.n_inputs), np.uint8)
    for i, row in enumerate(values):
        spikes[i, enc.encode(dict(zip(raw.metrics, row.tolist())))] = 1
    w, t = frozen(fold + "/seed0")
    current = x.astype(np.int32) @ w
    counts = spike_counts(current, t, TICKS)
    votes = counts.reshape(len(x), 5, 10).sum(2)
    if split == "val":
        with np.load(out / "val_predictions.npz") as old:
            for name, data in [("timestamps", ts), ("y", y), ("votes", votes)]:
                np.testing.assert_array_equal(old[name], data)
    m = x[:, :336]
    return (
        {
            "raw": np.column_stack(
                [values, np.diff(values, axis=0, prepend=values[:1])]
            ),
            "encoder": spikes,
            "memory": m,
            "hidden": x[:, 336:],
            "joint": x,
            "current": current / t,
            "counts": counts,
            "votes": votes,
            "memory3": np.column_stack([m, lag(m, 1), lag(m, 2)]),
        },
        y == 4,
        ts,
    )


def collisions(x, y):
    # Number of negative examples indistinguishable from each positive.
    _, idx = np.unique(x, axis=0, return_inverse=True)
    return np.bincount(idx[~y], minlength=len(x))[idx[y]]


def fit_fold(raw, fold, root):
    sets, labels, times = zip(*(stages(raw, fold, s) for s in SPLITS))
    outputs = [
        {"y": y, "ts": ts, "votes": data["votes"]}
        for y, ts, data in zip(labels, times, sets)
    ]
    for name in sets[0]:
        a, b, c = [data[name] for data in sets]
        for output, x, y in zip(outputs[1:], (b, c), labels[1:]):
            output["ties_" + name] = collisions(x, y)
            if name in ("memory", "hidden"):
                output["n_" + name] = x.sum(1)
        trees = ExtraTreesClassifier(
            n_estimators=128, min_samples_leaf=2, random_state=42, n_jobs=1
        )
        trees.fit(a, labels[0])
        scaler = StandardScaler().fit(a)
        logit = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000)
        logit.fit(scaler.transform(a), labels[0])
        for output, x in zip(outputs[1:], (b, c)):
            # Keep identical inputs tied across batches despite BLAS roundoff.
            output["trees_" + name] = trees.predict_proba(x)[:, 1].round(10)
            output["linear_" + name] = logit.decision_function(
                scaler.transform(x)
            ).round(10)
        print(fold, name, flush=True)
    for split, data in zip(SPLITS[1:], outputs[1:]):
        np.savez_compressed(root / f"{fold}_{split}.npz", **data)


def metrics(y, score):
    if not y.any() or y.all():
        return None
    return {
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
    }


def groups(data):
    silent = data["votes"].sum(1) == 0
    return {"all": np.ones(len(silent), bool), "silent": silent, "active": ~silent}


def gate(scores, positive, mask):
    # Strictly exceed the (budget+1)-th largest negative, including ties.
    budget = len(scores) // 1000
    negatives = scores[mask & ~positive]
    if len(negatives) <= budget:
        return -np.inf
    return np.partition(negatives, -1 - budget)[-1 - budget]


def alarms(root, names, val):
    result = {name: [] for name in names}
    for fold, d in zip(FOLDS, val):
        with np.load(root / f"{fold}_cal.npz") as cal:
            silent = groups(cal)["silent"]
            for name in names:
                cut = gate(cal[name], cal["y"], silent)
                fire = groups(d)["silent"] & (d[name] > cut)
                result[name].append(
                    {
                        "fold": fold,
                        "cut_exclusive": float(cut),
                        "tp": int(sum(fire & d["y"])),
                        "fp": int(sum(fire & ~d["y"])),
                    }
                )
    return result


def summarize(root):
    details = {}
    for fold in FOLDS:
        for split in SPLITS[1:]:
            with np.load(root / f"{fold}_{split}.npz") as data:
                names = [k for k in data if k.startswith(("linear_", "trees_"))]
                for group, mask in groups(data).items():
                    y = data["y"][mask]
                    details[f"{fold}/{split}/{group}"] = {
                        "n": len(y),
                        "events": int(y.sum()),
                        **{k: metrics(y, data[k][mask]) for k in names},
                    }
    val = [dict(np.load(root / f"{fold}_val.npz")) for fold in FOLDS]
    if not np.all(np.diff(np.concatenate([d["ts"] for d in val])) > 0):
        raise ValueError("Overlapping folds")
    aggregate = {}
    for group in groups(val[0]):
        rows = [details[f"{f}/val/{group}"] for f in FOLDS]
        total = sum(r["events"] for r in rows)
        scores = {"n": sum(r["n"] for r in rows), "events": total}
        for name in names:
            scores[name] = {
                metric: sum(r["events"] * r[name][metric] for r in rows if r[name])
                / total
                for metric in ("ap", "auc")
            }
        aggregate[group] = scores
    report = [
        "# Различимость скачков температуры от 6 °C за минуту",
        "",
        "Валидация seed 0. Для каждого отрезка модель обучена только на fit. Метрики усреднены по отрезкам с весом по числу скачков. В таблицах указаны ROC-AUC и средняя точность (AP). Чем выше, тем лучше. У постоянного прогноза ROC-AUC равна 0,5, AP равна частоте события в отрезке.",
    ]
    for group, title in [
        ("all", "Все окна"),
        ("silent", "Global молчит"),
        ("active", "Global голосует"),
    ]:
        z = aggregate[group]
        report.extend(
            [
                "",
                f"## {title} · {z['events']} из {z['n']}",
                "",
                "| Вход | ROC-AUC, линейная | AP, линейная | ROC-AUC, деревья | AP, деревья |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, label in [
            ("raw", "Телеметрия и изменение за минуту"),
            ("encoder", "Кодировщик"),
            ("memory", "Память"),
            ("hidden", "Hidden"),
            ("joint", "Память + Hidden"),
            ("current", "Входной ток Global / порог"),
            ("counts", "Числа спайков 50 нейронов"),
            ("votes", "Голоса пяти групп"),
            ("memory3", "Память за три минуты"),
        ]:
            a, b = z["linear_" + key], z["trees_" + key]
            report.append(
                f"| {label} | {a['auc']:.3f} | {a['ap']:.4f} | {b['auc']:.3f} | {b['ap']:.4f} |"
            )
    report.extend(
        [
            "",
            "## Скачки без голосов Global",
            "",
            "Для каждого скачка показано число спайков и количество обычных окон с полностью совпадающим вектором на том же отрезке валидации. Обычным считается окно с нагревом менее 6 °C.",
            "",
            "| Отрезок и индекс | Спайки памяти | Спайки Hidden | Совпадения памяти | Совпадения Hidden | Совпадения вместе | Совпадения голосов |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fold, d in zip(FOLDS, val):
        for j, i in enumerate(np.flatnonzero(d["y"])):
            if not d["votes"][i].any():
                report.append(
                    f"| {fold} / {i} | {d['n_memory'][i]} | {d['n_hidden'][i]} | {d['ties_memory'][j]} | {d['ties_hidden'][j]} | {d['ties_joint'][j]} | {d['ties_votes'][j]} |"
                )
    alerts = alarms(root, names, val)
    report.extend(
        [
            "",
            "## Дополнительные тревоги при молчании Global",
            "",
            "Порог каждого диагностического классификатора выбран на cal с лимитом одной ложной тревоги на 1 000 всех окон cal. На val частота может отличаться. Указаны найденные скачки из девяти и ложные тревоги, суммарно по трём отрезкам.",
            "",
            "| Вход | Найдено, линейная | Ложные, линейная | Найдено, деревья | Ложные, деревья |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in names:
        if name.startswith("trees_"):
            key = name[6:]
            counts = [
                sum(row[field] for row in alerts[method + key])
                for method in ("linear_", "trees_")
                for field in ("tp", "fp")
            ]
            report.append("| " + key + " | " + " | ".join(map(str, counts)) + " |")
    (root / "report.md").write_text("\n".join(report) + "\n")
    (root / "comparison.json").write_text(
        json.dumps(
            {"weighted_val": aggregate, "by_fold": details, "alarms": alerts}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    source = load_split(args.raw, "train")
    for fold in FOLDS:
        fit_fold(source, fold, args.output)
    summarize(args.output)
