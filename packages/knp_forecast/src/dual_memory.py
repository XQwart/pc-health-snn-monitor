"""Two effective decay rates in the fixed 4-neuron bank of each metric."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import altai_hardware as ah
import numpy as np
from evaluate_hybrid10 import dump, temporal_stop
from evaluate_tree10 import prepare_fold
from forecast_data import load_split
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND
from telemetry_encoder import TelemetryEncoder
from train_hybrid10 import train_population
from train_tree10 import train

BASE = Path("runs/hybrid10_full")
SLOW = np.arange(336) % 2 == 0


def dual(graph):
    (pop,) = graph.populations
    (proj,) = graph.projections
    if (
        pop.n_neurons != 336
        or not pop.leak_rev
        or pop.do_not_save
        or not np.all(pop.potential_leak == -1)
        or not np.all(pop.activation_threshold == 1)
    ):
        raise ValueError("expected deterministic_v1 memory")
    # Keep the original |delta| and weighted channels. Integrate both signs
    # of delta with three potential units per input and one unit of leak.
    slow = SLOW[proj.post]
    if not np.all(np.abs(proj.weight[slow]) == 1):
        raise ValueError("expected signed unit weights")
    return replace(
        graph,
        populations=[replace(pop, activation_threshold=np.where(SLOW, 5, 1))],
        projections=[replace(proj, weight=proj.weight * np.where(slow, 3, 1))],
    )


def prepare(dest, raw_dir):
    base = BASE / dest.name
    prepare_fold(base, dest)
    src = base / "ordinal"
    target = dest / "ordinal"
    config = "knp_workdir/config.txt"
    (target / config).parent.mkdir(exist_ok=True)
    shutil.copyfile(src / config, target / config)
    (target / "eval").mkdir()
    graph = dual(ah.load_altai_spec(base / "memory.npz"))
    ah.save_altai_spec(graph, dest / "memory.npz")
    rows = json.loads((src / "run.json").read_text())["split_rows"]
    stats = {}
    for split in ["fit", "cal", "val"] + (["test"] if dest.name == "f60" else []):
        raw = load_split(raw_dir, "test" if split == "test" else "train")
        enc = TelemetryEncoder.from_dict(json.loads((src / "encoder.json").read_text()))
        if tuple(c.name for c in enc.codes) != raw.metrics:
            raise ValueError("metric order mismatch")
        old, y = load_data(src, split)
        n = temporal_stop(src) if split == "val" else len(y)
        start = rows[split][0]
        with np.load(src / f"{split}_events.npz") as z:
            ts = z["timestamps"][:n]
        np.testing.assert_array_equal(raw.timestamps[start : start + n], ts)
        spikes = np.zeros((n, enc.n_inputs), np.uint8)
        for i, row in enumerate(raw.values[start : start + n]):
            spikes[i, enc.encode(dict(zip(raw.metrics, row.tolist())))] = 1
        m = ah.run_knp_altai_network(graph, spikes, backend_path=str(DEFAULT_BACKEND))
        ref, audit = ah.simulate_altai_network(graph, spikes)
        np.testing.assert_array_equal(m, ref)
        np.testing.assert_array_equal(m[:, ~SLOW], old[:n, ~SLOW])
        if not audit["within_16bit_potential"]:
            raise ValueError("potential overflow")
        stats[split] = {
            "windows": n,
            "changed": int(np.any(m != old[:n], axis=1).sum()),
            "fast": float(m[:, ~SLOW].sum(1).mean()),
            "slow": float(m[:, SLOW].sum(1).mean()),
            "original_signed": float(old[:n, SLOW].sum(1).mean()),
            "silent": int((m.sum(1) == 0).sum()),
            "min": int(audit["min_potential"]),
            "max": int(audit["max_potential"]),
        }
        np.savez_compressed(
            target / "eval" / f"{split}_output_spikes.npz",
            knp_memory_spikes=m,
            target_classes=y[:n],
        )
        print(dest, split, stats[split], flush=True)
    dump(dest / "activity.json", stats)


def fit(out):
    src = out.parent / "ordinal"
    seed = int(out.name[-1])
    train_population(src, out / "global", seed, 5, *load_data(src, "fit"), 5)
    train(src, out, seed)
