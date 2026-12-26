"""Homeostatic Hidden + Global WTA with quantization between KNP epochs."""

import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import altai_hardware as ah
import numpy as np
from compare_dual_memory import read
from compare_tree10 import RUNS
from competitive256 import train
from evaluate_competitive256 import candidate, select, votes
from evaluate_expansion256 import hidden
from evaluate_hybrid10 import dump, summary, temporal_stop
from evaluate_tree10 import prepare_fold
from forecast_data import load_split
from hidden256 import export
from homeostatic256 import train_hidden
from hybrid10 import infer
from multitick_head import load_data
from predict_hybrid10 import predict

MEM = Path("runs/hybrid10_full")
BASE = Path("runs/homeostatic256_full")
BOTH = Path("runs/epoch_quantized_full")


def hidden_files(fold):
    splits = ["fit", "cal", "val"] + (["test"] if fold == "f60" else [])
    return ["features.json", "expansion.npz", *(f"{s}_hidden.npz" for s in splits)]


def fit(out, *, hidden_only=False):
    seed = int(out.name.removeprefix("seed"))
    source = MEM / out.parent.name / "ordinal"
    ref = BASE / out.parent.name / out.name
    out.mkdir()
    frozen = BOTH / out.parent.name / out.name
    if hidden_only:
        # Reuse the exact input stream of the two-layer quantization experiment.
        for name in hidden_files(out.parent.name):
            shutil.copyfile(frozen / name, out / name)
        dump(out / "hidden_source.json", {"source": str(frozen), "epoch": 5})
    else:
        train_hidden(source, out, seed, quantize_between_epochs=True)
        export(source, out)
    train(source, out, seed, "global", quantize_between_epochs=not hidden_only)
    for layer in ["global"] if hidden_only else ["hidden", "global"]:
        with (
            np.load(out / layer / "initial.npz") as a,
            np.load(ref / layer / "initial.npz") as b,
        ):
            for k in ("head_mask", "weights"):
                np.testing.assert_array_equal(a[k], b[k])
    if hidden_only:
        with (
            np.load(frozen / "global/epoch1.npz") as a,
            np.load(out / "global/epoch1.npz") as b,
        ):
            np.testing.assert_array_equal(a["weights"], b["weights"])
    for epoch in range(1, 6):
        candidate(source, out, epoch)


def fit_all(root, jobs, *, hidden_only=False):
    root.mkdir(parents=True, exist_ok=False)
    for fold in ("f40", "f50", "f60"):
        prepare_fold(MEM / fold, root / fold)
    with ProcessPoolExecutor(
        jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        list(pool.map(partial(fit, hidden_only=hidden_only), [root / r for r in RUNS]))


def evaluate(root, r, raw_dir):
    out = root / r
    src = MEM / out.parent.name / "ordinal"
    w, t, skip_t = select(src, out)
    graph = ah.load_altai_spec(out / "global.npz")
    report = {}
    for split in ["val", "test"] if r.startswith("f60") else ["val"]:
        m, y = load_data(src, split)
        if split == "val":
            n = temporal_stop(src)
            m, y = m[:n], y[:n]
        file = f"{split}_predictions.npz"
        with (
            np.load(src / f"{split}_events.npz") as events,
            np.load(BASE / r / file) as old,
        ):
            ts = events["timestamps"][: len(y)]
            np.testing.assert_array_equal(ts, old["timestamps"])
            np.testing.assert_array_equal(y, old["y"])
        x = np.column_stack([m, hidden(out, split)])
        counts = votes(x, w, t)
        if raw_dir:
            raw = load_split(raw_dir, "train" if split == "val" else "test")
            start = read(src / "run.json")["split_rows"][split][0]
            rows = slice(start, start + len(y))
            np.testing.assert_array_equal(ts, raw.timestamps[rows])
            pred = predict(out, raw.values[rows], raw.metrics)
        else:
            pred = infer(graph, x)
        np.testing.assert_array_equal(pred, counts.argmax(1))
        results = {
            "global_wta": pred,
            "zero_hidden": votes(m, w[:336], t).argmax(1),
            "retuned": votes(m, w[:336], skip_t).argmax(1),
        }
        np.savez_compressed(out / file, timestamps=ts, y=y, votes=counts, **results)
        report[split] = {key: summary(p, y) for key, p in results.items()}
        report[split].update(
            checked=len(y),
            raw_windows=len(y) if raw_dir else 0,
            silent=int((counts.sum(1) == 0).sum()),
            mismatches=0,
        )
        dump(out / "metrics.json", report)
        print(out, split, report[split]["global_wta"]["macro_f1"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--stage", choices=["all", "fit", "evaluate", "report"], default="all"
    )
    parser.add_argument("--raw", type=Path)
    parser.add_argument(
        "--hidden-only",
        action="store_true",
        help="Reuse quantized Hidden and train Global with float32 between epochs",
    )
    args = parser.parse_args()
    if args.stage in ("all", "fit"):
        fit_all(args.output, args.jobs, hidden_only=args.hidden_only)
    if args.stage == "fit":
        return
    if args.hidden_only:
        from compare_hidden_quantized import compare
    else:
        from compare_epoch_quantized import compare

    if args.stage in ("all", "evaluate"):
        for r in RUNS:
            evaluate(args.output, r, args.raw)
    compare(args.output)


if __name__ == "__main__":
    main()
