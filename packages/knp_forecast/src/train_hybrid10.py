"""KNP Resource STDP from scratch on frozen memory shared with Ordinal."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from multitick_head import load_data
from native_classifier import DEFAULT_BACKEND, run_helper, sparse_head_mask

TICKS = 10
FANIN = 84


def initialize(seed, classes=5):
    return initialize_width(seed, 10 * classes)


def initialize_width(seed, width):
    mask = sparse_head_mask(336, width, FANIN, seed)
    weights = (
        np.random.default_rng(seed).uniform(-0.05, 0.05, mask.shape).astype(np.float32)
    )
    weights[~mask] = 0
    return weights, mask


def prepare(wd, source, memory, teacher, mask, ticks=TICKS):
    size, width = mask.shape
    config = dict(
        line.split()
        for line in (source / "knp_workdir/config.txt").read_text().splitlines()
    )
    config.update(
        n_inputs=size,
        n_memory=size,
        n_outputs=width,
        head_fanin=int(mask[:, 0].sum()),
        memory_do_not_save=1,
        memory_leak_rev=0,
        head_do_not_save=int(ticks == 1),
        presentation_ticks=ticks,
        backend_path=DEFAULT_BACKEND,
    )
    (wd / "config.txt").write_text("".join(f"{k} {v}\n" for k, v in config.items()))
    mask.astype(np.uint8).tofile(wd / "head_mask.u8")
    dopamine = np.full(width, 0.005, dtype=np.float32)
    rates = teacher.mean(axis=0)
    dopamine.tofile(wd / "teacher_dopa_w.f32")
    (-rates * dopamine).astype(np.float32).tofile(wd / "head_d_h.f32")
    # Frozen memory has already run at telemetry cadence. Identity relays
    # preserve KNP's two-step teacher delay during repeated presentation.
    for key in ("pre", "post"):
        np.arange(size, dtype=np.int32).tofile(wd / f"i2m_{key}.i32")
    np.ones(size, dtype=np.float32).tofile(wd / "i2m_weight.f32")
    with (wd / "train.txt").open("w") as f:
        for x, bits in zip(memory, teacher):
            prefix = " ".join(map(str, np.flatnonzero(x))) + " | "
            f.write((prefix + "0 " * (width - 1) + "0\n") * (ticks - 1))
            f.write(prefix + " ".join(map(str, bits.astype(int))) + "\n")


def train(fold, seed, epochs):
    source = fold / "ordinal"
    out = fold / f"seed{seed}"
    memory, labels = load_data(source, "fit")
    train_population(source, out, seed, epochs, memory, labels, 5)


def train_population(
    source, out, seed, epochs, memory, labels, classes, *, alternate_memory=None
):
    if epochs < 1 or seed < 0 or len(memory) != len(labels) or not len(labels):
        raise ValueError("invalid training input")
    if labels.min() < 0 or labels.max() >= classes:
        raise ValueError("label out of range")
    teacher = labels[:, None] == np.arange(classes * 10) // 10
    train_teacher(
        source, out, seed, epochs, memory, teacher, alternate_memory=alternate_memory
    )


def train_teacher(
    source,
    out,
    seed,
    epochs,
    memory,
    teacher,
    *,
    ticks=TICKS,
    init=None,
    reward_fn=None,
    alternate_memory=None,
    epoch_indices=None,
    quantize_between_epochs=False,
    direct_range=None,
):
    if (
        epochs < 1
        or seed < 0
        or teacher.ndim != 2
        or teacher.dtype != np.bool_
        or not teacher.size
        or len(memory) != len(teacher)
    ):
        raise ValueError(
            "expected a nonempty binary teacher matrix aligned with memory"
        )
    if alternate_memory is not None and (
        alternate_memory.shape != memory.shape or reward_fn is not None
    ):
        raise ValueError(
            "alternating inputs require aligned streams and a fixed teacher"
        )
    if epoch_indices is not None and (
        alternate_memory is not None
        or reward_fn is not None
        or epoch_indices.shape != (epochs, len(memory))
        or not np.issubdtype(epoch_indices.dtype, np.integer)
        or epoch_indices.min() < 0
        or epoch_indices.max() >= len(memory)
    ):
        raise ValueError("invalid epoch sampling plan")
    out.mkdir(parents=True, exist_ok=True)
    initial, mask = initialize_width(seed, teacher.shape[1]) if init is None else init
    if (
        ticks < 1
        or mask.shape != (memory.shape[1], teacher.shape[1])
        or initial.shape != mask.shape
        or np.ptp(mask.sum(0))
        or initial[~mask].any()
    ):
        raise ValueError("invalid ticks, weights or connectivity")
    if direct_range is not None:
        start_row, gain = direct_range
        if (
            not (0 < gain <= 1 and 0 <= start_row < len(initial))
            or any(x is not None for x in (alternate_memory, epoch_indices, reward_fn))
            or quantize_between_epochs
        ):
            raise ValueError("direct gain requires fixed replay and float weights")
        initial = initial.copy()
        initial[start_row:] *= gain
    np.savez_compressed(out / "initial.npz", weights=initial, head_mask=mask)
    log = []
    with tempfile.TemporaryDirectory() as temp:
        wd = Path(temp)
        if reward_fn is None and epoch_indices is None:
            prepare(wd, source, memory, teacher, mask, ticks)
            if direct_range is not None:
                with (wd / "config.txt").open("a") as config:
                    config.write(f"direct_start {start_row}\ndirect_gain {gain}\n")
        if alternate_memory is not None:
            # Only the replay file changes. Targets, mask and teacher rates stay fixed.
            alt = wd / "alternate"
            alt.mkdir()
            prepare(alt, source, alternate_memory, teacher, mask, ticks)
        previous = initial
        initial.tofile(wd / "in.f32")
        for epoch in range(1, epochs + 1):
            if reward_fn is not None:
                reward = reward_fn(memory, previous, teacher, seed, epoch)
                if (
                    reward.shape != teacher.shape
                    or reward.dtype != np.bool_
                    or (reward & ~teacher).any()
                ):
                    raise ValueError("invalid competitive reward")
                prepare(wd, source, memory, reward, mask, ticks)
                np.savez_compressed(out / f"reward{epoch}.npz", reward=reward)
            use_alt = alternate_memory is not None and epoch % 2 == 0
            stream = alternate_memory if use_alt else memory
            replay = wd / "alternate" if use_alt else wd
            if epoch_indices is not None:
                idx = epoch_indices[epoch - 1]
                stream = memory[idx]
                prepare(wd, source, stream, teacher[idx], mask, ticks)
            start = time.monotonic()
            run_helper(
                [
                    "train-epoch" if direct_range is None else "train-epoch-direct",
                    wd,
                    wd / "in.f32",
                    replay / "train.txt",
                    wd / "out.f32",
                    wd / "spikes",
                    1,
                    1,
                    "head",
                ]
            )
            weights = np.fromfile(wd / "out.f32", np.float32).reshape(mask.shape)
            if not np.isfinite(weights).all() or weights[~mask].any():
                raise RuntimeError("invalid head weights")
            relays = np.fromfile(wd / "spikes.mem.u8", np.uint8).reshape(
                len(memory), ticks, memory.shape[1]
            )
            spikes = np.fromfile(wd / "spikes", np.uint8).reshape(
                len(memory), ticks, mask.shape[1]
            )
            if not np.all(relays == stream[:, None, :]) or not spikes[:, -1].all():
                raise RuntimeError("memory replay or final teacher pulse mismatch")
            changed = int((np.abs(previous - weights) > 1e-7).sum())
            row = {
                "epoch": epoch,
                "changed": changed,
                "seconds": time.monotonic() - start,
                "matched_relays": True,
                "final_teacher_reset": True,
            }
            if direct_range is not None:
                row["direct_max_abs"] = float(np.abs(weights[start_row:]).max())
                row["direct_changed"] = int(
                    np.count_nonzero(weights[start_row:] != previous[start_row:])
                )
                if row["direct_max_abs"] > gain + 1e-6:
                    raise RuntimeError("direct weight outside normalized gain range")
            if reward_fn is not None:
                row["reward_counts"] = reward.sum(0).tolist()
            if alternate_memory is not None:
                row["memory"] = "dual" if use_alt else "original"
            if epoch_indices is not None:
                row["positive_counts"] = teacher[idx].sum(0).tolist()
                row["unique_windows"] = int(np.unique(idx).size)
            log.append(row)
            np.savez_compressed(out / f"epoch{epoch}.npz", weights=weights)
            if quantize_between_epochs and epoch < epochs:
                from epoch_quantization import project

                previous, codes, scales = project(weights, mask)
                previous.tofile(wd / "in.f32")
                np.savez_compressed(
                    out / f"transition{epoch}.npz", codes=codes, scales=scales
                )
                error = np.abs(previous[mask] - weights[mask])
                row["projection_mae"] = float(error.mean())
                row["projection_max"] = float(error.max())
            else:
                previous = weights
                (wd / "out.f32").replace(wd / "in.f32")
            print(out, row, flush=True)
    if not any(r["changed"] for r in log):
        raise RuntimeError("no STDP changes")
    (out / "training.json").write_text(
        json.dumps(
            {
                **(
                    {"direct_start": start_row, "direct_gain": gain}
                    if direct_range is not None
                    else {}
                ),
                "seed": seed,
                "from_scratch": True,
                "ticks": ticks,
                "fanin": int(mask[:, 0].sum()),
                "fit_windows": len(memory),
                (
                    "source_positive_counts"
                    if epoch_indices is not None
                    else "positive_counts"
                ): teacher.sum(0).tolist(),
                "epochs": log,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    train(args.fold, args.seed, args.epochs)
