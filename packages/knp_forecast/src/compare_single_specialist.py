"""Verify the frozen baseline, replay calibration and compare paired predictions."""

from dataclasses import asdict

import altai_hardware as ah
import numpy as np
from compare_dual_memory import class_tables, read
from compare_epoch_quantized import REF, summarize
from compare_hidden_quantized import test_intervals
from compare_specialist_wta import KEYS as HISTORY
from compare_specialist_wta import LABELS as OLD_LABELS
from compare_specialist_wta import NEW as BOTH
from compare_specialist_wta import interventions
from compare_specialist_wta import pair as previous_pair
from compare_tree10 import RUNS, paired_interval
from evaluate_competitive256 import votes
from evaluate_hybrid10 import dump, summary
from expansion256 import initialize_head
from run_single_specialist import GROUP
from run_specialist_wta import BASE, features
from single_specialist import CONTROL, audit_graph, graph_spec, margin, route, select
from specialist_wta import frozen

PREV = CONTROL
NEW = "single_specialist"
OLD = "a_only"
SMALL = "a20_blocks"
KEYS = [*HISTORY, NEW]
LABELS = [*OLD_LABELS, "A64"]
VARIANTS = [REF, BOTH, OLD, SMALL, NEW]
NAMES = ["Global", "A20 + B", "A20", "A20 по блокам", "A64 по блокам"]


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
    folder = out / "boundary"
    log = read(folder / "training.json")
    _, yfit = features(out, "fit")
    counts = np.bincount(yfit, minlength=5)[2:4]
    seed = int(out.name.removeprefix("seed")) + 5000
    if not (
        log["seed"] == seed
        and log["from_scratch"]
        and log["ticks"] == 10
        and log["fanin"] == 116
        and log["fit_windows"] == counts.sum()
        and len(log["epochs"]) == 5
        and all(
            e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
            for e in log["epochs"]
        )
    ):
        raise ValueError("unexpected training log")
    np.testing.assert_array_equal(log["positive_counts"], np.repeat(counts, GROUP))
    initial, mask = initialize_head(seed, 2 * GROUP)
    with np.load(folder / "initial.npz") as init:
        np.testing.assert_array_equal(init["weights"], initial)
        np.testing.assert_array_equal(init["head_mask"], mask)
    model = read(out / "model.json")
    w, t = frozen(r)
    x, y = features(out, "cal")
    v = votes(x, w, t)
    b, u, choice = select(folder, x, y, v)
    if choice != model["calibration"]:
        raise ValueError("calibration mismatch")
    graph = graph_spec(
        np.column_stack([w, b]), np.r_[t, u], choice["selected"]["gates"]
    )
    np.testing.assert_equal(
        asdict(ah.load_altai_spec(out / "specialist.npz")), asdict(graph)
    )
    if model["audit"] != audit_graph(graph):
        raise ValueError("export audit mismatch")
    with np.load(out / "parameters.npz") as params:
        for k, expected in {
            "w": w,
            "t": t,
            "b": b,
            "u": u,
            "gates": choice["selected"]["gates"],
        }.items():
            np.testing.assert_array_equal(params[k], expected)
    small = select(PREV / r / "boundary", x, y, v)
    sw, st, info = small
    expected_graph = graph_spec(
        np.column_stack([w, sw]), np.r_[t, st], info["selected"]["gates"], group=10
    )
    np.testing.assert_equal(
        asdict(ah.load_altai_spec(out / "control20/specialist.npz")),
        asdict(expected_graph),
    )
    return {"fit": counts.tolist(), "a64": choice, "a20": small[2]}, small


def pair(out, r, split, small):
    data = previous_pair(PREV / r, r, split)
    x, y = features(out, split)
    with (
        np.load(out / f"{split}_predictions.npz") as z,
        np.load(out / "parameters.npz") as pars,
        np.load(BASE / r / f"{split}_predictions.npz") as old,
    ):
        for k in ("timestamps", "y", "votes"):
            np.testing.assert_array_equal(z[k], old[k])
        np.testing.assert_array_equal(y, data["y"])
        np.testing.assert_array_equal(z["timestamps"], data["timestamps"])
        v = z["votes"]
        base = v.argmax(1)
        np.testing.assert_array_equal(base, data[REF])
        diff = margin(x, pars["b"], pars["u"])
        np.testing.assert_array_equal(diff, z["margins"])
        p = route(v, diff, pars["gates"])
        np.testing.assert_array_equal(p, z["pred"])
        metrics = read(out / "metrics.json")[split]
        if metrics["raw_windows"] != len(y) or any(
            metrics[k] != val for k, val in summary(p, y).items()
        ):
            raise ValueError("inconsistent KNP verification metrics")
        changed = base != p
        if not (
            np.isin(base[changed], [2, 3]).all()
            and (base[changed] + p[changed] == 5).all()
        ):
            raise ValueError("only a 2/3 switch is permitted")
    b, u, ctrl = small
    data[SMALL] = route(v, margin(x, b, u), ctrl["selected"]["gates"])
    eligible = np.flatnonzero(np.isin(base, [2, 3]))
    with np.load(out / "control20" / f"{split}.npz") as check:
        np.testing.assert_array_equal(check["indices"], eligible)
        np.testing.assert_array_equal(check["pred"], data[SMALL][eligible])
    data[NEW] = p
    return data


def compare(root):
    controls = {}
    samples = {}

    def audit_run(out, r):
        diag, controls[r] = audit(out, r)
        return diag

    def load_pair(out, r, split):
        a = pair(out, r, split, controls[r])
        samples[f"{r} {split}"] = a
        return a

    result = summarize(root, KEYS, PREV, audit_run, load_pair, controls=[OLD, SMALL])
    folds = [samples[r + " val"] for r in RUNS[:3]]
    tests = [samples[r + " test"] for r in RUNS[2:]]
    result["test_ci95"] = test_intervals(tests, VARIANTS)
    result["control20"] = {
        "val_ci95": paired_interval(folds, [REF, SMALL])[REF],
        "test_ci95": test_intervals(tests, [REF, SMALL])[REF],
        "checked": sum(int(np.isin(a[REF], [2, 3]).sum()) for a in samples.values()),
    }
    result["ci95"].update(paired_interval(folds, [OLD, SMALL, NEW]))
    samples["pooled seed0"] = {
        k: np.concatenate([a[k] for a in folds]) for k in [*VARIANTS, "y"]
    }
    edits = {name: interventions(a["y"], a[REF], a[NEW]) for name, a in samples.items()}
    result["edits"] = edits
    result["control20"]["edits"] = {
        name: interventions(a["y"], a[REF], a[SMALL]) for name, a in samples.items()
    }
    result["test_by_seed"] = {
        r: {k: summary(a[k], a["y"]) for k in VARIANTS} for r, a in zip(RUNS[2:], tests)
    }
    scores = {
        name: {k: summary(a[k], a["y"])["macro_f1"] for k in VARIANTS}
        for name, a in samples.items()
    }
    for split in ("val", "test"):
        scores["f60 mean " + split] = {
            k: float(np.mean([scores[r + " " + split][k] for r in RUNS[2:]]))
            for k in VARIANTS
        }
    result["scores"] = scores
    dump(root / "comparison.json", result)
    report(root, result)


def report(root, result):
    scores = result["scores"]
    lines = [
        "# Homeostatic + Single Specialist WTA",
        "",
        "Прогноз изменения средней температуры ядер CPU за одну минуту. Эксперт A64 может только заменить класс 2 (1,5–3 °C) на 3 (3–6 °C) или наоборот. Веса и пороги исходной Global WTA зафиксированы.",
        "",
        "## Macro-F1 по пяти классам",
        "",
        "| Отрезок | " + " | ".join(NAMES) + " | Δ A64 к Global |",
        "|---|" + "---:|" * (len(NAMES) + 1),
    ]
    first = ["pooled seed0", "f60 mean val", "f60 mean test"]
    for name in first + [k for k in scores if k not in first]:
        row = scores[name]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{row[k]:.4f}" for k in VARIANTS)
            + f" | {row[NEW] - row[REF]:+.4f} |"
        )
    lines += [
        "",
        "Общая валидация (pooled seed0) объединяет 6 682 окна трёх непересекающихся отрезков. В строках mean усреднены три запуска f60. Все три использовали одни и те же 4 531 тестовое окно.",
        "",
        "A20 + B — предыдущая сеть с двумя экспертами. A20 отключает B без повторного подбора порогов. A20 по блокам использует архивные веса A20 с повторным выбором эпохи и порогов по правилам A64.",
        "",
        f"A64 проверен в KNP от исходной телеметрии. Для контроля A20 по блокам проверены в KNP все {result['control20']['checked']} окон с исходным ответом 2 или 3 от сохранённых спайков памяти и Hidden. На остальных окнах остаётся ответ Global.",
        "",
        "## Парные разности Macro-F1",
        "",
        "В каждой ячейке приведены разность A64 с указанным вариантом и приближённый 95%-й интервал. Бутстрэп по часовым блокам, 3 000 повторов при фиксированных моделях. На валидации блоки выбираются внутри отрезков, на тесте они общие для всех запусков.",
        "",
        "| Вариант | Общая валидация | Средний тест |",
        "|---|---:|---:|",
    ]
    for k, label in zip(VARIANTS[:-1], NAMES[:-1]):
        cells = []
        for split, ci in [("pooled seed0", "ci95"), ("f60 mean test", "test_ci95")]:
            lo, hi = result[ci][k]
            d = scores[split][NEW] - scores[split][k]
            cells.append(f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    v0, v1 = result["control20"]["val_ci95"]
    t0, t1 = result["control20"]["test_ci95"]
    lines += [
        "",
        f"Отдельно для A20 по блокам относительно Global 95%-й интервал на общей валидации составляет [{v0:+.5f}, {v1:+.5f}], на среднем тесте [{t0:+.5f}, {t1:+.5f}].",
        "",
        "## Вмешательства после калибровки по блокам",
        "",
        "В каждой тройке указаны число изменений класса, число исправленных ошибок и число потерянных правильных ответов. Изменение одного ошибочного класса на другой учитывается только в первом числе.",
        "",
        "| Отрезок | A20, изменил / исправил / потерял | A64, изменил / исправил / потерял |",
        "|---|---:|---:|",
    ]
    for name, row in result["edits"].items():
        triples = [
            " / ".join(str(a[k]) for k in ("changed", "fixed", "lost"))
            for a in [result["control20"]["edits"][name], row]
        ]
        lines.append(f"| {name} | {triples[0]} | {triples[1]} |")
    lines += [
        "",
        "## Калибровка A64 и контрольного A20",
        "",
        "Окна fit и каждого блока cal показаны парами для классов 2 и 3. Ширина измеряется в голосах. Δ по блокам относится к пяти классам относительно Global. Отключение сохраняет исходный ответ на всех окнах.",
        "",
        "| Запуск | Эксперт | Fit | Блоки cal | Эпоха | Пороги групп | Граница | Ширина | Δ по трём блокам | Cal до | Cal после |",
        "|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r, diag in result["diagnostics"].items():
        for expert in ("a64", "a20"):
            a = diag[expert]
            epoch = a["epochs"][a["epoch"] - 1]
            base = a["widths"][0]
            selected = a["selected"]
            width = selected["width"] if selected["width"] is not None else "Выкл"
            deltas = " / ".join(
                f"{s - b:+.4f}" for s, b in zip(selected["blocks"], base["blocks"])
            )
            fit = "/".join(map(str, diag["fit"]))
            support = ", ".join(f"{n}/{m}" for n, m in a["support"])
            thresholds = "/".join(map(str, epoch["thresholds"]))
            lines.append(
                f"| {r} | {expert.upper()} | {fit} | {support} | {a['epoch']} | {thresholds} | {epoch['cut']} | {width} | {deltas} | {base['pooled']:.4f} | {selected['pooled']:.4f} |"
            )
    lines += [
        "",
        "## Ошибки на границе 3 °C",
        "",
        "| Отрезок | Модель | Истинный 2 → 3 | Истинный 3 → 2 | F1 класса 2 | F1 класса 3 | Нагрев ≥3 °C, TP / FP / FN |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in {
        "pooled seed0": result["pooled"],
        **result["test_by_seed"],
    }.items():
        for k, label in zip(VARIANTS, NAMES):
            m = metrics[k]
            cm = m["confusion_matrix"]
            f = m["class_f1"]
            events = " / ".join(str(m["3"][s]) for s in ["tp", "fp", "fn"])
            lines.append(
                f"| {name} | {label} | {cm[2][3]} | {cm[3][2]} | {f[2]:.4f} | {f[3]:.4f} | {events} |"
            )
    lines += [
        "",
        "## Все варианты",
        "",
        "«Гомеостаз» соответствует Global, «Эксперты» — A20 + B. Валидация f40, f50 и f60 занимает 60–70%, 70–80% и 80–100% обучающего ряда. Тест предшествует обучению и использовался при сравнении архитектур многократно.",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for name, row in result["macro_f1"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines.append("")
    lines += class_tables(result["pooled"], KEYS, LABELS)
    lines += [
        "## Проверки",
        "",
        f"В KNP CPU проверено {result['checked']} прогнозов, из них {result['raw']} от исходной телеметрии с повторами по seed. Решения графа совпали с расчётом, исходные голоса Global сохранены. Физическая AltAI не использовалась.",
        "",
        "[Протокол и выводы](../../docs/single_specialist.md) · [Результаты в JSON](comparison.json) · [Два эксперта](../specialist_wta_full/report.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
