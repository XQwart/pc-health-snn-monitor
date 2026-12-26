"""Isolate intermediate Hidden quantization from Global weight rounding."""

import numpy as np
from compare_dual_memory import class_tables, read
from compare_epoch_quantized import KEYS as HISTORY
from compare_epoch_quantized import LABELS as OLD_LABELS
from compare_epoch_quantized import NEW as FULL
from compare_epoch_quantized import REF, audit_layer, summarize
from compare_epoch_quantized import pair as previous_pair
from compare_tree10 import RUNS
from evaluate_hybrid10 import dump
from run_epoch_quantized import BASE, BOTH, hidden_files

NEW = "hidden_quantized"
KEYS = [*HISTORY, NEW]
LABELS = [*OLD_LABELS, "Только Hidden"]
VARIANTS = [REF, FULL, NEW]
NAMES = ["Исходная", "Оба слоя", "Только Hidden"]


def verify_hidden(out, frozen):
    for name in hidden_files(out.parent.name):
        if (out / name).read_bytes() != (frozen / name).read_bytes():
            raise ValueError(f"{out}: changed frozen artifact {name}")
    if read(out / "hidden_source.json") != {"source": str(frozen), "epoch": 5}:
        raise ValueError("unexpected hidden checkpoint")


def audit(out, r):
    frozen = BOTH / r
    verify_hidden(out, frozen)
    log = read(out / "global/training.json")
    if (
        not log["from_scratch"]
        or len(log["epochs"]) != 5
        or not all(
            e["matched_relays"] and e["final_teacher_reset"] and e["changed"]
            for e in log["epochs"]
        )
    ):
        raise ValueError("incomplete Global training")
    audit_layer(out, r, "global", quantized=False)
    for name in ["global/initial.npz", "global/epoch1.npz", "cal1.npz"]:
        with np.load(out / name) as a, np.load(frozen / name) as b:
            for k in b.files:
                np.testing.assert_array_equal(a[k], b[k])
    models = [read(d / "model.json") for d in [BASE / r, frozen, out]]
    for model in models:
        if model["selected_epoch"] != 1 + int(np.argmax(model["cal_macro"])):
            raise ValueError("unexpected epoch selection")
    features = read(out / "features.json")
    for graph in [features, models[-1]]:
        audit = graph["audit"]
        if not (audit["within_8bit_weights"] and audit["within_4_unique_weights"]):
            raise ValueError("AltAI limits exceeded")
    return {
        "source": str(frozen),
        "epochs": [m["selected_epoch"] for m in models],
        "cal": [max(m["cal_macro"]) for m in models],
        "cal_first": models[-1]["cal_macro"][0],
        "both_silent": read(frozen / "metrics.json")["val"]["silent"],
        "features": features["activity"]["val"],
    }


def pair(out, r, split):
    data = previous_pair(BOTH / r, r, split)
    with np.load(out / f"{split}_predictions.npz") as z:
        for k in ("timestamps", "y"):
            np.testing.assert_array_equal(z[k], data[k])
        np.testing.assert_array_equal(z["global_wta"], z["votes"].argmax(1))
        data.update(
            {
                NEW: z["global_wta"],
                "new_zero": z["zero_hidden"],
                "new_retuned": z["retuned"],
                "silent": z["votes"].sum(1) == 0,
            }
        )
    return data


def test_intervals(samples, variants=VARIANTS):
    """Resample the same hourly blocks across all models and seeds."""
    y = samples[0]["y"].astype(int)
    idx = np.arange(len(y)) // 60
    n = int(idx[-1] + 1)
    blocks = []
    for a in samples:
        for key in ("timestamps", "y"):
            np.testing.assert_array_equal(a[key], samples[0][key])
        blocks.append(
            [np.bincount(idx * 25 + y * 5 + a[k], minlength=n * 25) for k in variants]
        )
    blocks = np.array(blocks).reshape(len(samples), len(variants), n, 25)
    rng = np.random.default_rng(42)
    multiplicities = rng.multinomial(n, np.full(n, 1 / n), size=3000)
    matrices = (multiplicities @ blocks).reshape(len(samples), len(variants), -1, 5, 5)
    f1 = (
        2
        * np.diagonal(matrices, axis1=-2, axis2=-1)
        / np.maximum(1, matrices.sum(-1) + matrices.sum(-2))
    )
    averages = f1.mean(-1).mean(0)
    return {
        k: np.percentile(averages[-1] - averages[i], [2.5, 97.5]).tolist()
        for i, k in enumerate(variants[:-1])
    }


def compare(root):
    tests = []

    def load_pair(out, r, split):
        a = pair(out, r, split)
        if split == "test":
            tests.append(a)
        return a

    result = summarize(root, KEYS, BOTH, audit, load_pair)
    result["test_ci95"] = test_intervals(tests)
    full = read(BOTH / "comparison.json")["pooled"]
    for k in ["new_zero", "new_retuned"]:
        result["pooled"]["both_" + k] = full[k]
    dump(root / "comparison.json", result)
    report(root, result)


def report(root, result):
    rows, diag, p = result["macro_f1"], result["diagnostics"], result["pooled"]
    lines = [
        "# Homeostatic + Global WTA с квантованием между эпохами только в Hidden",
        "",
        "Все три модели используют квантованные веса при прогнозе нагрева CPU на следующую минуту. Названия столбцов указывают, в каких слоях веса дополнительно округляются между эпохами Resource STDP. В первых трёх столбцах с результатами показана Macro-F1. Разности рассчитаны для варианта «Только Hidden» до округления метрик.",
        "",
        "| Отрезок | Исходная | Оба слоя | Только Hidden | Δ к исходной | Δ к обоим слоям |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    first = ["pooled seed0", "f60 mean val", "f60 mean test"]
    for key in first + [name for name in rows if name not in first]:
        a, b, c = (rows[key][KEYS.index(k)] for k in VARIANTS)
        lines.append(
            f"| {key} | {a:.4f} | {b:.4f} | {c:.4f} | {c - a:+.4f} | {c - b:+.4f} |"
        )
    lines += [
        "",
        f"В pooled объединены {p[NEW]['n_samples']} непересекающихся окон seed 0 из трёх последовательных отрезков 60–70%, 70–80% и 80–100% обучающего ряда. Строки mean усредняют три инициализации f60 на одинаковых окнах. Тест хронологически предшествует обучению и уже неоднократно использовался при сравнении моделей.",
        "",
        "## Разность Macro-F1 и её неопределённость",
        "",
        "Приближённые 95%-е интервалы получены парным бутстрэпом по блокам из 60 минут, 3 000 повторов. Для общей валидации блоки выбираются внутри каждого отрезка. На тесте одни и те же блоки используются для всех трёх инициализаций. Интервалы относятся к фиксированным моделям.",
        "",
        "| Модель для сравнения | Общая валидация | Средний тест |",
        "|---|---:|---:|",
    ]
    for name, k in zip(NAMES[:2], VARIANTS[:2]):
        intervals = [result[key][k] for key in ["ci95", "test_ci95"]]
        lines.append(
            f"| {name} | "
            + " | ".join(f"[{lo:+.5f}, {hi:+.5f}]" for lo, hi in intervals)
            + " |"
        )
    lines += [
        "",
        f"На общей валидации по сравнению с исходной моделью изменилось {result['changed']} прогнозов. Исправлено ошибок — {result['fixed']}, потеряно верных ответов — {result['lost']}.",
        "",
        "## Эпохи, калибровка и активность Global",
        "",
        "В каждой тройке слева исходная модель, в середине квантование обоих слоёв, справа только Hidden. Эпоха Global выбирается по максимальной Macro-F1 на cal. Для двух вариантов с одинаковым Hidden веса Global и прогнозы на cal после первой эпохи совпали. В окнах без голосов при равенстве всех пяти сумм выбирается класс 0.",
        "",
        "| Запуск | Эпоха Global | Macro-F1 cal | Окон без голосов на val |",
        "|---|---:|---:|---:|",
    ]
    for r, d in diag.items():
        epochs = " / ".join(map(str, d["epochs"]))
        cal = " / ".join(f"{v:.4f}" for v in d["cal"])
        lines.append(
            f"| {r} | {epochs} | {cal} | {d['val']['base_silent']} / {d['both_silent']} / {d['val']['silent']} |"
        )
    silent = sum(diag[r]["both_silent"] for r in RUNS[:3])
    lines += [
        f"| pooled seed0 | — | — | {result['base_silent']} / {silent} / {result['silent']} |",
        "",
        "## Вклад Hidden на общей валидации",
        "",
        "Для двух контрольных расчётов отключены спайки Hidden на входе обученной головы. В последнем столбце пороги Global дополнительно настроены на cal.",
        "",
        "| Вариант | Полная модель | Без Hidden | Без Hidden с калибровкой |",
        "|---|---:|---:|---:|",
    ]
    for name, models in zip(
        NAMES,
        [
            [REF, "zero_hidden", "retuned"],
            [FULL, "both_new_zero", "both_new_retuned"],
            [NEW, "new_zero", "new_retuned"],
        ],
    ):
        lines.append(
            f"| {name} | "
            + " | ".join(f"{p[k]['macro_f1']:.4f}" for k in models)
            + " |"
        )
    lines += [
        "",
        "## Macro-F1 всех вариантов",
        "",
        "«Гомеостаз» соответствует исходной Homeostatic + Global WTA. Два последних столбца соответствуют промежуточному квантованию обоих слоёв и только Hidden.",
        "",
        "| Отрезок | " + " | ".join(LABELS) + " |",
        "|---|" + "---:|" * len(KEYS),
    ]
    for key, row in rows.items():
        lines.append(f"| {key} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    lines.append("")
    lines += class_tables(p, KEYS, LABELS)
    lines += [
        "## Проверки",
        "",
        f"Проверено {result['checked']} прогнозов KNP с повторами по seed, из них {result['raw']} от исходной телеметрии. Все решения совпали с расчётом по сохранённым признакам. Проверены граф и спайки Hidden, начальные веса, маски, переходы Global между эпохами и ограничения графов AltAI. Физическая AltAI не использовалась.",
        "",
        "[Протокол и выводы](../../docs/hidden_quantized.md) · [Метрики и диагностика](comparison.json) · [Оба слоя](../epoch_quantized_full/report.md) · [Исходная модель](../homeostatic256_full/report.md)",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
