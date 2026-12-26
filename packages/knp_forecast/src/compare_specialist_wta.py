"""Recompute paired metrics, calibration decisions and per-expert interventions."""

from pathlib import Path

import numpy as np
from compare_dual_memory import class_tables, read
from compare_epoch_quantized import REF, summarize
from compare_hidden_quantized import KEYS as HISTORY
from compare_hidden_quantized import LABELS as PREV_LABELS
from compare_hidden_quantized import pair as previous_pair
from compare_hidden_quantized import test_intervals
from compare_tree10 import RUNS
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from evaluate_tree10 import select_node
from run_specialist_wta import BASE, EXPERTS, features, targets
from specialist_wta import frozen, route, thresholds, tune
from tree10 import margins

PREV = Path("runs/hidden_quantized_full")
NEW = "specialists"
KEYS = [*HISTORY, NEW]
LABELS = [*PREV_LABELS, "Эксперты"]
CONTROLS = ["a_only", "b_only"]


def audit(out, r):
    ref = BASE / r
    for path in [
        "expansion.npz",
        "../memory.npz",
        "../ordinal/encoder.json",
        "../ordinal/target_definition.json",
    ]:
        if (out / path).read_bytes() != (ref / path).read_bytes():
            raise ValueError(f"{path} changed")
    model = read(out / "model.json")
    if not (
        model["audit"]["within_8bit_weights"]
        and model["audit"]["within_4_unique_weights"]
    ):
        raise ValueError("invalid graph")
    _, yfit = features(out, "fit")
    x, y = features(out, "cal")
    w, t = frozen(r)
    with np.load(out / "parameters.npz") as params:
        np.testing.assert_array_equal(w, params["w"])
        np.testing.assert_array_equal(t, params["t"])
        b, u = params["b"], params["u"]
        np.testing.assert_array_equal(params["gates"], model["gates"])
        np.testing.assert_array_equal(params["cuts"], model["cuts"])
    for i, (name, (keep, pos), (cal, labels)) in enumerate(
        zip(EXPERTS, targets(yfit), targets(y))
    ):
        folder = out / name
        log = read(folder / "training.json")
        if not (
            log["from_scratch"]
            and log["fit_windows"] == int(keep.sum())
            and len(log["epochs"]) == 5
            and log["ticks"] == 10
            and log["fanin"] == 116
        ):
            raise ValueError("unexpected training budget")
        positives = int(pos[keep].sum())
        np.testing.assert_array_equal(
            log["positive_counts"], np.repeat([keep.sum() - positives, positives], 10)
        )
        if not all(
            e["matched_relays"] and e["changed"] and e["final_teacher_reset"]
            for e in log["epochs"]
        ):
            raise ValueError("incomplete STDP run")
        weight, threshold, cut, node = select_node(folder, x[cal], labels[cal])
        if node != model["experts"][name] or cut != model["cuts"][i]:
            raise ValueError("invalid binary calibration")
        cols = slice(i * 20, (i + 1) * 20)
        np.testing.assert_array_equal(weight, b[:, cols])
        np.testing.assert_array_equal(threshold, u[cols])
    v = votes(x, w, t)
    if model["baseline_cal"] != summary(v.argmax(1), y)["macro_f1"]:
        raise ValueError("incorrect Global calibration score")
    diff = margins(x, b, u)
    widths, gates, score = tune(v, diff, model["cuts"], y)
    np.testing.assert_array_equal(widths, model["widths"])
    np.testing.assert_array_equal(gates, model["gates"])
    if score != model["cal"] or score + 1e-12 < model["baseline_cal"]:
        raise ValueError("calibration mismatch")
    diag = {
        k: model[k]
        for k in ["widths", "cuts", "gates", "experts", "cal", "baseline_cal"]
    }
    base = v.argmax(1)
    eligible = np.isin(base, [2, 3])
    direct = route(v, diff, thresholds(model["cuts"], (0, None)))
    diag["direct_a_cal"] = interventions(y, base, direct) | {
        "eligible": int(eligible.sum()),
        "recoverable": int((eligible & np.isin(y, [2, 3]) & (base != y)).sum()),
    }
    return diag


def interventions(y, base, p):
    changed = base != p
    return {
        "changed": int(changed.sum()),
        "fixed": int((changed & (p == y)).sum()),
        "lost": int((changed & (base == y)).sum()),
        "macro_f1": summary(p, y)["macro_f1"],
    }


def pair(out, r, split):
    data = previous_pair(PREV / r, r, split)
    name = f"{split}_predictions.npz"
    with (
        np.load(out / name) as z,
        np.load(BASE / r / name) as old,
        np.load(out / "parameters.npz") as pars,
    ):
        for k in ("timestamps", "y"):
            np.testing.assert_array_equal(data[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        v = z["votes"]
        np.testing.assert_array_equal(v, old["votes"])
        raw = v.argmax(1)
        np.testing.assert_array_equal(data[REF], raw)
        diff = z["margins"]
        x, _ = features(out, split)
        np.testing.assert_array_equal(diff, margins(x, pars["b"], pars["u"]))
        g = pars["gates"]
        pred = z["pred"]
        np.testing.assert_array_equal(pred, route(v, diff, g))
        a = np.where(np.isin(raw, [2, 3]), pred, raw)
        b = np.where(raw == 4, pred, raw)
        np.testing.assert_array_equal(a, route(v, diff, [g[0], g[1], 101]))
        np.testing.assert_array_equal(b, route(v, diff, [101, 101, g[2]]))
        np.testing.assert_array_equal(pred[raw < 2], raw[raw < 2])
    return {k: data[k] for k in [*HISTORY, "timestamps", "y"]} | {
        NEW: pred,
        "a_only": a,
        "b_only": b,
        "silent": v.sum(1) == 0,
        "base_silent": v.sum(1) == 0,
    }


def compare(root):
    samples = {}

    def load_pair(out, r, split):
        a = pair(out, r, split)
        samples[r + " " + split] = a
        return a

    result = summarize(root, KEYS, PREV, audit, load_pair, controls=CONTROLS)
    tests = [samples[r + " test"] for r in RUNS[2:]]
    result["test_ci95"] = test_intervals(tests, [REF, NEW])[REF]
    samples["pooled seed0"] = {
        k: np.concatenate([samples[r + " val"][k] for r in RUNS[:3]])
        for k in [REF, NEW, *CONTROLS, "y"]
    }
    result["edits"] = {
        name: {k: interventions(a["y"], a[REF], a[k]) for k in CONTROLS + [NEW]}
        for name, a in samples.items()
    }
    result["test_by_seed"] = {
        r: {k: summary(a[k], a["y"]) for k in [REF, *CONTROLS, NEW]}
        for r, a in zip(RUNS[2:], tests)
    }
    dump(root / "comparison.json", result)
    report(root, result)


def report(root, result):
    rows, diag, p = result["macro_f1"], result["diagnostics"], result["pooled"]
    lines = [
        "# Homeostatic + Specialist WTA",
        "",
        "Прогноз нагрева CPU на следующую минуту. Эксперт A уточняет только решения 2 и 3. Эксперт B может отклонить решение 4 в пользу лучшего класса из 0–3 по исходным голосам. Граф Hidden, веса и пороги Global сохранены. Выбор эксперта определяется исходным победителем. Решения 0 и 1 остаются неизменными.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | Global | Только A | Только B | A и B | Δ к Global |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    first = ["pooled seed0", "f60 mean val", "f60 mean test"]
    for k in first + [name for name in rows if name not in first]:
        base, new = rows[k][KEYS.index(REF)], rows[k][-1]
        if k.startswith("f60 mean"):
            split = k.split()[-1]
            controls = [
                np.mean(
                    [
                        result["edits"][r + " " + split][key]["macro_f1"]
                        for r in RUNS[2:]
                    ]
                )
                for key in CONTROLS
            ]
        else:
            controls = [result["edits"][k][key]["macro_f1"] for key in CONTROLS]
        lines.append(
            f"| {k} | {base:.4f} | {controls[0]:.4f} | {controls[1]:.4f} | {new:.4f} | {new - base:+.4f} |"
        )
    lines += [
        "",
        "В pooled объединены 6 682 непересекающихся валидационных окна seed 0. Строки mean усредняют три инициализации f60. Варианты с одним экспертом рассчитаны по тем же голосам с отключением второго эксперта без повторной калибровки.",
        "",
        "Приближённые 95%-е интервалы разности Macro-F1 относительно Global получены парным бутстрэпом по 60-минутным блокам, 3 000 повторов. Валидация пересобирается внутри каждого отрезка, на тесте блоки общие для всех инициализаций. Модели зафиксированы.",
        "",
        "| Оценка | Нижняя граница | Верхняя граница |",
        "|---|---:|---:|",
    ]
    for name, (lo, hi) in [
        ("Общая валидация", result["ci95"][REF]),
        ("Средний тест", result["test_ci95"]),
    ]:
        lines.append(f"| {name} | {lo:+.5f} | {hi:+.5f} |")
    lines += [
        "",
        "## Вмешательства экспертов",
        "",
        "В тройке указаны число изменений класса, число исправленных ошибок и число потерянных правильных ответов. Изменение одного ошибочного класса на другой учитывается только в первом числе.",
        "",
        "| Отрезок | А, изменил / исправил / потерял | B, изменил / исправил / потерял |",
        "|---|---:|---:|",
    ]
    for name, d in result["edits"].items():
        cells = [
            " / ".join(str(d[k][s]) for s in ("changed", "fixed", "lost"))
            for k in CONTROLS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Обучение и калибровка",
        "",
        "В каждой паре первым указан эксперт A, вторым B. Ширина задаёт отступ в голосах от границы бинарного классификатора. При нуле эксперт даёт ответ без зоны неопределённости. «Выкл» сохраняет решение Global для всей группы.",
        "",
        "| Запуск | Окон fit | Эпоха | Граница | Ширина | Macro-F1 cal до | После |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        widths = " / ".join("Выкл" if w is None else str(w) for w in d["widths"])
        counts, epochs = [
            " / ".join(str(d["experts"][e][k]) for e in EXPERTS)
            for k in ("fit", "epoch")
        ]
        cuts = " / ".join(map(str, d["cuts"]))
        lines.append(
            f"| {r} | {counts} | {epochs} | {cuts} | {widths} | {d['baseline_cal']:.4f} | {d['cal']:.4f} |"
        )
    lines += [
        "",
        "## Какие ошибки может исправить A",
        "",
        "Пороги A подбираются на окнах cal с истинными классами 2 и 3. При прогнозе эксперт может пересмотреть все ответы Global с этими номерами. Исправимы только ошибки 2 → 3 и 3 → 2. Последние три столбца показывают результат на cal при нулевой ширине у A и отключённом B.",
        "",
        "| Запуск | Ответов 2 или 3 | Исправимых ошибок | Исправлено | Потеряно | Δ Macro-F1 к Global |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r, d in diag.items():
        a = d["direct_a_cal"]
        lines.append(
            f"| {r} | {a['eligible']} | {a['recoverable']} | {a['fixed']} | {a['lost']} | {a['macro_f1'] - d['baseline_cal']:+.4f} |"
        )
    lines += [
        "",
        "## Ошибки по классам на общей валидации",
        "",
        "| Модель | 3–6 °C приняты за 1,5–3 | 1,5–3 °C приняты за 3–6 | <0,5 °C приняты за ≥6 | Верно ≥6 из 24 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, k in zip(
        ["Global", "Только A", "Только B", "А и B"], [REF, *CONTROLS, NEW]
    ):
        cm = p[k]["confusion_matrix"]
        lines.append(f"| {name} | {cm[3][2]} | {cm[2][3]} | {cm[0][4]} | {cm[4][4]} |")
    lines += [
        "",
        "## F1 каждого класса на тесте",
        "",
        "| Запуск | Модель | <0,5 °C | 0,5–1,5 °C | 1,5–3 °C | 3–6 °C | ≥6 °C | Accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, scores in result["test_by_seed"].items():
        for k, label in [(REF, "Global"), (NEW, "A и B")]:
            values = [*scores[k]["class_f1"], scores[k]["class_accuracy"]]
            lines.append(
                f"| {r} | {label} | " + " | ".join(f"{v:.4f}" for v in values) + " |"
            )
    lines += [
        "",
        "## Обнаружение нагрева на тесте",
        "",
        "В каждой тройке указаны обнаруженные события, ложные тревоги и пропуски. Все три запуска используют одни и те же 4 531 окно.",
        "",
        "| Запуск | Модель | ≥3 °C, TP / FP / FN | ≥6 °C, TP / FP / FN |",
        "|---|---|---:|---:|",
    ]
    for r, scores in result["test_by_seed"].items():
        for k, label in [(REF, "Global"), (NEW, "A и B")]:
            values = [
                " / ".join(str(scores[k][cut][s]) for s in ("tp", "fp", "fn"))
                for cut in ("3", "4")
            ]
            lines.append(f"| {r} | {label} | {values[0]} | {values[1]} |")
    lines += [
        "",
        "## Сравнение всех вариантов",
        "",
        "«Гомеостаз» соответствует исходной Homeostatic + Global WTA. Фолды f40, f50 и f60 используют для валидации 60–70%, 70–80% и 80–100% обучающего ряда. Тест предшествует обучающему периоду и уже использовался при сравнении архитектур.",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for k, row in rows.items():
        lines.append(f"| {k} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines.append("")
    lines += class_tables(p, KEYS, LABELS)
    lines += [
        "## Проверки",
        "",
        f"Проверено {result['checked']} прогнозов в KNP CPU, из них {result['raw']} от исходной телеметрии с повторами по seed. Решения импульсного графа совпали с расчётом по голосам. Проверены неизменность Global и Hidden, области вмешательства экспертов, параметры обучения и калибровка. Физическая AltAI не использовалась.",
        "",
        "[Протокол и выводы](../../docs/specialist_wta.md) · [Метрики и диагностика](comparison.json) · [Исходная модель](../homeostatic_repeat_full/report.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
