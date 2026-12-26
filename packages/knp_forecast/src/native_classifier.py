"""Native KNP CPU classifier helpers for the CPU heating-force task.

The trainable ``memory -> class_head`` projection, the teacher-driven synaptic
resource updates and all spike routing are executed by KNP's single-threaded
CPU backend.  Python prepares host-encoded input events, writes a sparse network
description for the C++ helper, selects integer output thresholds on fit/cal,
and computes metrics.  It never updates KNP plastic weights itself.

KNP 2.0 has no separate supervised-learning API.  The verified label-aware
mechanism is a teacher population (or input channel lines) connected to the
plastic head with ordinary delta projections using ``OutputType.DOPAMINE`` and
``OutputType.EXCITATORY``.  The helper uses that mechanism, locks learning
during validation/test, and reads trained weights back through
``knp::framework::synchronization::get_network_copy``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from telemetry_encoder import TelemetryEncoder

ORDINAL_THRESHOLDS = (0.5, 1.5, 3.0, 6.0)
ORDINAL_NAMES = (
    "without noticeable heating",
    "weak heating",
    "moderate heating",
    "strong heating",
    "very strong heating",
)
STAGE1_THRESHOLD_C = 3.0
KNP_VERSION = "2.0.0"
REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_LIB_DIR = Path(os.environ.get("KNP_RUNTIME_LIB_DIR", REPO_ROOT / "docker/runtime/bin"))
DEFAULT_BACKEND = Path(os.environ.get(
    "KNP_CPU_BACKEND", RUNTIME_LIB_DIR / "libknp-cpu-single-threaded-backend.so.2.0.0"
))
DEFAULT_NATIVE_RUNNER = Path(os.environ.get("KNP_NATIVE_RUNNER", REPO_ROOT / "build/native/knp_native_runner"))
DEFAULT_EXTRA_LIB_DIR = Path(os.environ.get("KNP_EXTRA_LIB_DIR", RUNTIME_LIB_DIR))


@dataclass(frozen=True)
class TargetDefinition:
    """Versioned definition of the CPU heating target."""

    temperature_metrics: tuple[str, ...]
    thresholds_c: tuple[float, ...] = ORDINAL_THRESHOLDS
    aggregation: str = "mean"
    horizon_minutes: int = 1

    def __post_init__(self) -> None:
        if not self.temperature_metrics:
            raise ValueError("temperature_metrics must not be empty")
        if tuple(self.thresholds_c) != ORDINAL_THRESHOLDS:
            raise ValueError("v1 uses the fixed four ordinal thresholds")
        if self.horizon_minutes != 1:
            raise ValueError("v1 supports a one minute horizon")

    @property
    def n_classes(self) -> int:
        return len(self.thresholds_c) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature_metrics": list(self.temperature_metrics),
            "thresholds_c": list(self.thresholds_c),
            "aggregation": self.aggregation,
            "horizon_minutes": self.horizon_minutes,
            "classes": [
                {
                    "id": i,
                    "name": name,
                    "lower_c": None if i == 0 else self.thresholds_c[i - 1],
                    "upper_c": None if i == len(ORDINAL_NAMES) - 1 else self.thresholds_c[i],
                }
                for i, name in enumerate(ORDINAL_NAMES)
            ],
        }


def default_cpu_temperature_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    """Select CPU core temperature sensors from the 84-metric dataset.

    GPU core temperatures are deliberately excluded: the task is heating of the
    CPU, and the dataset has dedicated ``p0_core*_temp`` and ``p1_core*_temp``
    CPU sensor columns.
    """
    selected = tuple(
        m
        for m in metrics
        if (m.startswith("p0_core") or m.startswith("p1_core")) and m.endswith("_temp")
    )
    if not selected:
        raise ValueError("no CPU core temperature metrics found")
    return selected


def cpu_temperature(
    values: np.ndarray, metrics: Sequence[str], names: Sequence[str]
) -> np.ndarray:
    """Aggregate available CPU temperature columns row by row."""
    values = np.asarray(values, dtype=np.float64)
    metric_list = list(metrics)
    positions = [metric_list.index(name) for name in names]
    selected = values[:, positions]
    valid = np.isfinite(selected)
    count = valid.sum(axis=1)
    total = np.where(valid, selected, 0.0).sum(axis=1)
    if np.any(count == 0):
        raise ValueError("a row has no finite CPU temperature metric")
    return total / count


def make_target(
    values: np.ndarray,
    metrics: Sequence[str],
    definition: TargetDefinition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return temperature, next-minute delta and class/teacher labels."""
    temperature = cpu_temperature(values, metrics, definition.temperature_metrics)
    delta = temperature[1:] - temperature[:-1]
    classes = np.searchsorted(
        np.asarray(definition.thresholds_c), delta, side="right"
    ).astype(np.int8)
    teacher = np.stack(
        [delta >= threshold for threshold in definition.thresholds_c], axis=1
    ).astype(np.uint8)
    return temperature, classes, teacher


def build_teacher_stream(classes: np.ndarray, length: int = 1) -> np.ndarray:
    """Encode classes as ordinal bits on the final tick of each sample."""
    if length < 1:
        raise ValueError("teacher length must be >= 1")
    classes = np.asarray(classes, dtype=np.int64)
    if np.any((classes < 0) | (classes > 4)):
        raise ValueError("v1 teacher supports classes 0..4")
    result = np.zeros((len(classes), length, 4), dtype=np.uint8)
    for bit in range(4):
        result[:, -1, bit] = (classes >= bit + 1).astype(np.uint8)
    return result


def class_counts(classes: np.ndarray) -> dict[str, int]:
    counts = np.bincount(np.asarray(classes, dtype=np.int64), minlength=5)
    return {str(i): int(counts[i]) for i in range(5)}


def save_training_package(
    output: str | Path,
    encoder: TelemetryEncoder,
    definition: TargetDefinition,
    input_spikes: np.ndarray,
    classes: np.ndarray,
    teacher: np.ndarray,
    *,
    split: str = "train",
) -> None:
    """Persist the host-side package consumed by native KNP training."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "encoder.json").write_text(
        json.dumps(encoder.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (output / "target_definition.json").write_text(
        json.dumps(definition.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    (output / "class_counts.json").write_text(
        json.dumps(class_counts(classes), indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output / f"{split}_events.npz",
        input_spikes=np.asarray(input_spikes, dtype=np.uint8),
        classes=np.asarray(classes, dtype=np.int8),
        teacher=np.asarray(teacher, dtype=np.uint8),
    )


def encode_segment(
    encoder: TelemetryEncoder,
    split: Any,
    rows: slice,
    definition: TargetDefinition,
) -> dict[str, Any]:
    """Encode one continuous chronological segment and build pair labels.

    The encoder and KNP memory are reset at the segment start.  The last row has
    no target inside the segment, so input rows and labels both have
    ``len(segment) - 1`` entries.
    """
    start, stop, _ = rows.indices(split.rows)
    if stop - start < 2:
        raise ValueError("native training segment needs at least two minutes")
    encoder.reset()
    spikes = np.zeros((stop - start, encoder.n_inputs), dtype=np.uint8)
    values = split.values[start:stop]
    timestamps = split.timestamps[start:stop]
    for local_t, row in enumerate(values):
        sample = dict(zip(split.metrics, row.tolist()))
        spikes[local_t, encoder.encode(sample)] = 1
    encoder.reset()
    temperature, classes, teacher_bits = make_target(
        values, split.metrics, definition
    )
    return {
        "input_spikes": spikes[:-1],
        "classes": classes,
        "teacher_bits": teacher_bits,
        "temperature": temperature,
        "timestamps": timestamps[:-1],
    }


def prepare_native_events(
    split: Any, rows: slice, definition: TargetDefinition
) -> dict[str, Any]:
    """Prepare chronological events from the repository's ``forecast_data.Split``.

    Encoder fitting is restricted to ``rows``.  This helper is kept for the
    package API and uses the segment reset semantics above.
    """
    from forecast_data import rows_as_segment

    fit_segment = rows_as_segment(split, rows)
    encoder = TelemetryEncoder.fit([fit_segment], split.metrics)
    segment = encode_segment(encoder, split, rows, definition)
    segment["encoder"] = encoder
    return segment


@dataclass(frozen=True)
class FixedMemory:
    """Deterministic 336-neuron fixed memory layer (4 neurons per metric)."""

    n_memory: int
    thresholds: np.ndarray
    leaks: np.ndarray
    pre: np.ndarray
    post: np.ndarray
    weight: np.ndarray


def build_fixed_memory(encoder: TelemetryEncoder) -> FixedMemory:
    """Build the deterministic fixed input->memory projection.

    Every metric has four AltAILIF memory neurons wired only to that metric's
    own encoder delta lines (never level lines).  The four roles use fixed
    integer weights with different signs to expose signed changes, absolute
    change magnitude and strongest-threshold changes.  This topology is small
    enough for AltAI fan-in and independent of target labels.
    """
    ups: list[list[int]] = []
    downs: list[list[int]] = []
    offset = 0
    for code in encoder.codes:
        n_level = len(code.centers)
        n_delta = len(code.delta_thresholds)
        ups.append([offset + n_level + i for i in range(n_delta)])
        downs.append([offset + n_level + n_delta + i for i in range(n_delta)])
        offset += code.size

    pre: list[int] = []
    post: list[int] = []
    weight: list[int] = []
    n_metrics = len(encoder.codes)
    for m in range(n_metrics):
        for role in range(4):
            neuron = 4 * m + role
            for i, line in enumerate(ups[m]):
                if role == 0:
                    w = 1
                elif role == 1:
                    w = 1
                elif role == 2:
                    w = -1
                else:
                    w = 2 if i == len(ups[m]) - 1 else 1
                pre.append(line)
                post.append(neuron)
                weight.append(w)
            for i, line in enumerate(downs[m]):
                if role == 0:
                    w = -1
                elif role == 1:
                    w = 1
                elif role == 2:
                    w = 1
                else:
                    w = -2 if i == len(downs[m]) - 1 else -1
                pre.append(line)
                post.append(neuron)
                weight.append(w)

    n_memory = 4 * n_metrics
    return FixedMemory(
        n_memory=n_memory,
        thresholds=np.ones(n_memory, dtype=np.int32),
        leaks=np.full(n_memory, -1, dtype=np.int32),
        pre=np.asarray(pre, dtype=np.int32),
        post=np.asarray(post, dtype=np.int32),
        weight=np.asarray(weight, dtype=np.int32),
    )



@dataclass(frozen=True)
class FixedHidden:
    """Deterministic fixed memory -> hidden AltAILIF reservoir layer."""

    n_hidden: int
    thresholds: np.ndarray
    leaks: np.ndarray
    pre: np.ndarray
    post: np.ndarray
    weight: np.ndarray


def build_fixed_hidden(
    memory: FixedMemory,
    *,
    n_hidden: int = 64,
    fanin: int = 8,
    threshold: int = 2,
    leak: int = 0,
    seed: int = 0,
) -> FixedHidden:
    """Build a deterministic fixed sparse memory -> hidden projection.

    Hidden neurons combine random subsets of memory neurons (co-activation
    features).  They are fixed and do not receive teacher/dopamine signals;
    only the following hidden -> class_head projection is trained in KNP.
    """
    if n_hidden < 1 or fanin < 1:
        raise ValueError("n_hidden and fanin must be positive")
    if fanin > memory.n_memory:
        raise ValueError("hidden fanin exceeds memory neuron count")
    rng = np.random.default_rng(seed)
    pre: list[int] = []
    post: list[int] = []
    weight: list[float] = []
    for hidden_idx in range(n_hidden):
        chosen = rng.choice(memory.n_memory, size=fanin, replace=False)
        for memory_idx in chosen.tolist():
            pre.append(int(memory_idx))
            post.append(hidden_idx)
            weight.append(1.0)
    return FixedHidden(
        n_hidden=n_hidden,
        thresholds=np.full(n_hidden, int(threshold), dtype=np.int32),
        leaks=np.full(n_hidden, int(leak), dtype=np.int32),
        pre=np.asarray(pre, dtype=np.int32),
        post=np.asarray(post, dtype=np.int32),
        weight=np.asarray(weight, dtype=np.float32),
    )


def load_revised_carry_memory(
    encoder: TelemetryEncoder,
    spec_path: str | Path,
    *,
    reference_encoder_path: str | Path | None = None,
) -> tuple[FixedMemory, dict[str, Any]]:
    """Load the fixed memory layer from the verified Revised Carry export.

    The exported ``altai_spec.npz`` contains the trained PyTorch leaky layer
    (336 AltAILIF neurons, 1608 synapses) and the matching encoder.  The
    encoder dictionary is checked for exact equality before reusing the memory
    parameters, so this variant is a controlled fixed-memory initialisation,
    not hidden retraining.
    """
    spec_path = Path(spec_path)
    if not spec_path.is_file():
        raise FileNotFoundError(f"Revised Carry spec not found: {spec_path}")
    with np.load(spec_path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"]))
        populations = meta.get("populations", [])
        projections = meta.get("projections", [])
        if not populations or not projections:
            raise ValueError("altai_spec.npz has no populations/projections")
        pop = populations[0]
        proj = projections[0]
        if proj.get("src_pop") != "input" or proj.get("dst_pop") != pop.get("name"):
            raise ValueError("first projection is not input -> memory")
        thresholds = np.asarray(data["pop_0_thr"], dtype=np.int32)
        leaks = np.asarray(data["pop_0_leak"], dtype=np.int32)
        pre = np.asarray(data["proj_0_pre"], dtype=np.int32)
        post = np.asarray(data["proj_0_post"], dtype=np.int32)
        weight = np.asarray(data["proj_0_weight"], dtype=np.float32)

    expected_memory = 4 * len(encoder.codes)
    n_memory = int(pop["n_neurons"])
    if n_memory != expected_memory:
        raise ValueError(f"spec memory size {n_memory} != encoder topology {expected_memory}")
    if thresholds.shape != (n_memory,) or leaks.shape != (n_memory,):
        raise ValueError("spec memory parameter size mismatch")
    if not (pre.shape == post.shape == weight.shape):
        raise ValueError("spec input->memory arrays have different sizes")
    if np.any(pre < 0) or np.any(pre >= encoder.n_inputs):
        raise ValueError("spec input line index out of encoder range")
    if np.any(post < 0) or np.any(post >= n_memory):
        raise ValueError("spec memory neuron index out of range")

    if reference_encoder_path is not None:
        reference_encoder_path = Path(reference_encoder_path)
        if reference_encoder_path.is_file():
            reference = json.loads(reference_encoder_path.read_text(encoding="utf-8"))
            if reference != encoder.to_dict():
                raise ValueError(
                    "current TelemetryEncoder does not exactly match the "
                    f"reference encoder in {reference_encoder_path}"
                )

    memory = FixedMemory(
        n_memory=n_memory,
        thresholds=thresholds,
        leaks=leaks,
        pre=pre,
        post=post,
        weight=weight,
    )
    memory_meta = {
        "source": "revised_carry_export",
        "spec_path": str(spec_path),
        "reference_encoder_path": str(reference_encoder_path) if reference_encoder_path else None,
        "memory_name": pop.get("name"),
        "memory_neurons": n_memory,
        "memory_synapses": int(pre.size),
        "potential_reset_value": int(pop.get("potential_reset_value", 0)),
        "negative_activation_threshold": int(pop.get("negative_activation_threshold", 32767)),
        "is_diff": bool(pop.get("is_diff", False)),
        "is_reset": bool(pop.get("is_reset", True)),
        "leak_rev": bool(pop.get("leak_rev", True)),
        "saturate": bool(pop.get("saturate", True)),
        "do_not_save": bool(pop.get("do_not_save", False)),
        "input_to_memory_delay": int(proj.get("delay", 1)),
        "encoder_exact_match": True,
        "note": (
            "Memory weights/params are reused from the verified PyTorch Revised "
            "Carry export as a fixed feature extractor; only memory->head is "
            "trained in KNP."
        ),
    }
    return memory, memory_meta

def runtime_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs = [str(RUNTIME_LIB_DIR), str(DEFAULT_BACKEND.parent)]
    if DEFAULT_EXTRA_LIB_DIR.is_dir():
        lib_dirs.append(str(DEFAULT_EXTRA_LIB_DIR))
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.extend(existing.split(":"))
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(lib_dirs))
    if extra:
        env.update(extra)
    return env


def resolve_backend_path(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path)
    elif os.environ.get("KNP_CPU_BACKEND"):
        candidate = Path(os.environ["KNP_CPU_BACKEND"])
    else:
        candidate = DEFAULT_BACKEND
    if not candidate.is_file():
        raise FileNotFoundError(f"KNP CPU backend not found: {candidate}")
    return candidate


def resolve_native_runner(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path)
    elif os.environ.get("KNP_NATIVE_RUNNER"):
        candidate = Path(os.environ["KNP_NATIVE_RUNNER"])
    else:
        candidate = DEFAULT_NATIVE_RUNNER
    build_script = REPO_ROOT / "packages/knp_forecast/native/build.sh"
    if not candidate.is_file():
        subprocess.run([str(build_script)], check=True)
    if not candidate.is_file():
        raise FileNotFoundError(
            f"KNP native runner not found: {candidate}; run {build_script}"
        )
    return candidate


def run_helper(
    args: Sequence[str | Path],
    *,
    runner: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    runner = resolve_native_runner(runner)
    result = subprocess.run(
        [str(runner), *[str(a) for a in args]],
        env=runtime_env(env),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"KNP native helper failed ({result.returncode}): {args}\n"
            f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-4000:]}"
        )
    return result


def run_stage0_probe(
    output_dir: str | Path,
    *,
    backend_path: str | Path | None = None,
    runner_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the stage-0 minimal KNP plasticity probe and save its report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend_path(backend_path)
    report_path = out / "stage0_probe_raw.json"
    result = run_helper(
        ["probe", report_path, backend],
        runner=Path(runner_path) if runner_path else None,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["knp_version"] = KNP_VERSION
    report["runner_stdout_tail"] = result.stdout.splitlines()[-1:] if result.stdout else []
    report["note"] = (
        "Stage 0 minimal network uses a 2-neuron memory and 2-neuron plastic "
        "AltAILIF head with a teacher DOPAMINE projection. It is not a classifier."
    )
    (out / "stage0_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report



def select_direct_skip_inputs(
    input_spikes: np.ndarray,
    target_bits: np.ndarray,
    fanin: int,
) -> dict[str, Any]:
    """Select fit-only direct input lines for the optional input -> head path.

    The selection uses absolute Pearson correlation on fit between each binary
    input line and each teacher bit.  Each output head neuron receives at most
    ``fanin`` direct plastic synapses; together with the 336 memory synapses
    this keeps the head fan-in within the AltAI-2 limit of 512.
    """
    x = np.asarray(input_spikes, dtype=np.float64)
    y = np.asarray(target_bits, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("input_spikes and target_bits must be aligned 2-D arrays")
    if fanin <= 0:
        return {
            "pre": np.zeros(0, dtype=np.int32),
            "post": np.zeros(0, dtype=np.int32),
            "linear": np.zeros(0, dtype=np.int32),
            "fanin": 0,
            "selection": "disabled",
        }
    fanin = min(int(fanin), x.shape[1])
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    line_ids = np.arange(x.shape[1], dtype=np.int64)
    pre: list[int] = []
    post: list[int] = []
    linear: list[int] = []
    for j in range(y.shape[1]):
        yj = y[:, j]
        y_std = float(yj.std())
        if y_std == 0.0:
            score = np.zeros(x.shape[1], dtype=np.float64)
        else:
            covariance = ((x - x_mean) * (yj - yj.mean())[:, None]).mean(axis=0)
            denom = np.where(x_std > 0.0, x_std * y_std, np.inf)
            score = np.abs(covariance / denom)
            score[~np.isfinite(score)] = 0.0
        # Stable deterministic tie-break by input line index.
        order = np.lexsort((line_ids, -score))
        chosen = order[:fanin]
        pre.extend(int(v) for v in chosen)
        post.extend([j] * len(chosen))
        linear.extend(range(j * x.shape[1], (j + 1) * x.shape[1]))
    return {
        "pre": np.asarray(pre, dtype=np.int32),
        "post": np.asarray(post, dtype=np.int32),
        "linear": np.asarray(linear, dtype=np.int32),
        "fanin": fanin,
        "selection": "fit_only_abs_pearson_correlation_top_k",
    }

def write_workdir(
    directory: str | Path,
    *,
    backend_path: str | Path,
    encoder: TelemetryEncoder,
    memory: FixedMemory,
    n_outputs: int,
    initial_weights: np.ndarray,
    config: Mapping[str, Any],
    head_d_h: np.ndarray | None = None,
    teacher_dopa_w: np.ndarray | None = None,
    head_thresholds: np.ndarray | None = None,
    skip_pre: np.ndarray | None = None,
    skip_post: np.ndarray | None = None,
    skip_w: np.ndarray | None = None,
    hidden: FixedHidden | None = None,
    hidden_d_h: np.ndarray | None = None,
    hidden_dopa_w: np.ndarray | None = None,
) -> Path:
    """Write the sparse network description consumed by the C++ helper."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "memory_thr.i32").write_bytes(
        np.asarray(memory.thresholds, dtype=np.int32).tobytes()
    )
    (directory / "memory_leak.i32").write_bytes(
        np.asarray(memory.leaks, dtype=np.int32).tobytes()
    )
    (directory / "i2m_pre.i32").write_bytes(np.asarray(memory.pre, dtype=np.int32).tobytes())
    (directory / "i2m_post.i32").write_bytes(np.asarray(memory.post, dtype=np.int32).tobytes())
    (directory / "i2m_weight.f32").write_bytes(np.asarray(memory.weight, dtype=np.float32).tobytes())
    weights = np.asarray(initial_weights, dtype=np.float32)
    plastic_pre = hidden.n_hidden if hidden is not None else memory.n_memory
    if weights.shape != (plastic_pre, n_outputs):
        raise ValueError(f"expected weights shape {(plastic_pre, n_outputs)}, got {weights.shape}")
    (directory / "w0.f32").write_bytes(weights.tobytes())
    if hidden is not None:
        (directory / "hidden_thr.i32").write_bytes(hidden.thresholds.astype(np.int32).tobytes())
        (directory / "hidden_leak.i32").write_bytes(hidden.leaks.astype(np.int32).tobytes())
        (directory / "m2h_pre.i32").write_bytes(hidden.pre.astype(np.int32).tobytes())
        (directory / "m2h_post.i32").write_bytes(hidden.post.astype(np.int32).tobytes())
        (directory / "m2h_weight.f32").write_bytes(hidden.weight.astype(np.float32).tobytes())
    if hidden_d_h is not None:
        (directory / "hidden_d_h.f32").write_bytes(np.asarray(hidden_d_h, dtype=np.float32).tobytes())
    if hidden_dopa_w is not None:
        (directory / "hidden_dopa_w.f32").write_bytes(
            np.asarray(hidden_dopa_w, dtype=np.float32).tobytes()
        )
    if head_d_h is not None:
        (directory / "head_d_h.f32").write_bytes(np.asarray(head_d_h, dtype=np.float32).tobytes())
    if teacher_dopa_w is not None:
        (directory / "teacher_dopa_w.f32").write_bytes(
            np.asarray(teacher_dopa_w, dtype=np.float32).tobytes()
        )
    if head_thresholds is not None:
        (directory / "head_threshold.i32").write_bytes(
            np.asarray(head_thresholds, dtype=np.int32).tobytes()
        )
    if skip_pre is not None and skip_post is not None and len(skip_pre):
        (directory / "skip_pre.i32").write_bytes(np.asarray(skip_pre, dtype=np.int32).tobytes())
        (directory / "skip_post.i32").write_bytes(np.asarray(skip_post, dtype=np.int32).tobytes())
        if skip_w is None:
            raise ValueError("skip_pre/skip_post provided without skip_w")
        (directory / "skip_w_init.f32").write_bytes(np.asarray(skip_w, dtype=np.float32).tobytes())
    full_config = {
        "backend_path": str(Path(backend_path)),
        "n_inputs": encoder.n_inputs,
        "n_memory": memory.n_memory,
        "n_hidden": hidden.n_hidden if hidden is not None else 0,
        "n_outputs": n_outputs,
        "input_delay": 1,
        "plastic_delay": 1,
        "input_to_memory_delay": 1,
        "teacher_dopamine_delay": 2,
        "teacher_excitatory_delay": 2,
        "skip_delay": 2,
        "memory_do_not_save": 0,
        "memory_leak_rev": 1,
        "memory_saturate": 1,
        "head_leak_rev": 0,
        "head_saturate": 1,
        "head_do_not_save": 1,
        "dopamine_plasticity_period": 10,
        "dopamine_plasticity_time": 10,
        "d_u": 0.0,
        "stability": 0.0,
        "stability_change_parameter": 0.0,
        "isi_max": 10,
        "synapse_sum_threshold_coefficient": 0.0,
        "synaptic_resource_threshold": 1e30,
        "resource_drain_coefficient": 0,
        "write_memory_spikes": 1,
    }
    full_config.update(config)
    (directory / "config.txt").write_text(
        "\n".join(f"{key} {value}" for key, value in full_config.items()) + "\n",
        encoding="utf-8",
    )
    return directory


def write_events(path: str | Path, input_spikes: np.ndarray, teacher_bits: np.ndarray) -> None:
    """Write one ``index... | bit...`` line per chronological sample."""
    path = Path(path)
    teacher_bits = np.asarray(teacher_bits, dtype=np.int64)
    with path.open("w", encoding="utf-8") as handle:
        for row, bits in zip(input_spikes, teacher_bits):
            indices = np.flatnonzero(row)
            handle.write(" ".join(map(str, indices.tolist())))
            handle.write(" | ")
            handle.write(" ".join(map(str, bits.tolist())))
            handle.write("\n")


def read_output_spikes(path: str | Path, n_samples: int, n_outputs: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    expected = n_samples * n_outputs
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {data.size}")
    return data.reshape(n_samples, n_outputs)


def print_metrics_summary(metrics: Mapping[str, Any], name: str) -> None:
    if "silence" in metrics:
        print(f"{name}: macro_f1={metrics['macro_f1']:.4f} silence={metrics['silence']:.4f}")
    elif "macro_f1" in metrics:
        bits = ", ".join(f"{v:.3f}" for v in metrics["bit_f1"])
        print(
            f"{name}: macro_f1={metrics['macro_f1']:.4f} "
            f"class_acc={metrics['class_accuracy']:.4f} "
            f"bit_f1=[{bits}] invalid={metrics['invalid_code_share']:.4f}"
        )
    else:
        print(
            f"{name}: f1={metrics['f1']:.4f} acc={metrics['accuracy']:.4f} "
            f"pred_rate={metrics['pred_rate']:.4f} target_rate={metrics['target_rate']:.4f}"
        )


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return float(num / den) if den else default


def sparse_head_mask(n_pre: int, n_outputs: int, fanin: int, seed: int) -> np.ndarray:
    """Independent permutations per neuron, nested subsets across fan-ins."""
    if not 1 <= fanin <= n_pre:
        raise ValueError("head fan-in must be between 1 and the input count")
    rng = np.random.default_rng([seed, 48])
    mask = np.zeros((n_pre, n_outputs), dtype=bool)
    for j in range(n_outputs):
        mask[rng.permutation(n_pre)[:fanin], j] = True
    return mask


def ordinal_votes(values: np.ndarray) -> np.ndarray:
    """Fifth largest of eight potentials meets t iff at least five meet t.

    All units of a group share a threshold. This also pools binary spikes.
    """
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] not in (4, 32):
        raise ValueError("expected four single neurons or four groups of eight")
    if values.shape[1] == 4:
        return values
    return np.partition(values.reshape(-1, 4, 8), 3, axis=2)[:, :, 3]


def decode_ordinal(bits: np.ndarray) -> np.ndarray:
    """Close gaps below the highest active threshold, preserving valid codes."""
    bits = np.asarray(bits)
    if bits.ndim != 2 or bits.shape[1] != 4:
        raise ValueError("expected four ordinal bits per sample")
    return ((bits > 0) * np.arange(1, 5)).max(axis=1)


def column_rewards(memory, weights, classes, winners, seed):
    """Gate teacher lines by the strongest fit responses at epoch start."""
    if winners not in (2, 10) or weights.shape != (memory.shape[1], 50):
        raise ValueError("expected 5 columns of 10 with 2 or 10 winners")
    rows = np.arange(len(memory))
    scores = (memory.astype(np.float64) @ weights.astype(np.float64)).reshape(-1, 5, 10)
    active = scores[rows, classes]
    # Randomize exact ties only, e.g. when all memory neurons are silent.
    ties = np.random.default_rng(seed).random(active.shape)
    order = np.lexsort((ties, -active), axis=1)
    rewards = np.zeros_like(scores, dtype=np.uint8)
    rewards[rows[:, None], classes[:, None], order[:, :winners]] = 1
    return rewards.reshape(-1, 50)


def column_votes(spikes):
    """Count votes in each class. Argmax favors the lower index on ties."""
    spikes = np.asarray(spikes)
    if spikes.ndim != 2 or spikes.shape[1] != 50:
        raise ValueError("expected 50 class spikes per sample")
    return (spikes.reshape(-1, 5, 10) > 0).sum(axis=2)


def select_column_thresholds(potentials, targets, *, multistart=False):
    """Calibrate five shared integer thresholds on teacher-off cal spikes."""
    potentials = np.asarray(potentials, dtype=np.float64)
    if potentials.ndim != 2 or potentials.shape[1] != 50:
        raise ValueError("expected 50 potentials per sample")
    x = potentials.reshape(-1, 5, 10)
    if (targets.shape != (len(x), 5) or not np.all(targets.sum(axis=1) == 1)
            or not np.all((targets == 0) | (targets == 1))):
        raise ValueError("expected five one-hot targets")
    labels = targets.argmax(axis=1)

    def score(votes):
        cm = np.bincount(5 * labels + votes.argmax(axis=1), minlength=25).reshape(5, 5)
        return np.mean(2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1)))

    candidates = []
    for j in range(5):
        vals = np.unique(np.clip(np.floor(x[:, j]).astype(np.int64) + 1, 1, 65535))
        if len(vals) > 64:
            vals = vals[np.linspace(0, len(vals)-1, 64).astype(int)]
        candidates.append(np.unique(np.r_[1, vals]))
    starts = [np.ones(5, dtype=np.int32)]
    if multistart:
        # Quantized potentials have a different scale for each output column.
        peaks = x.max(axis=2)
        for q in (0.90, 0.99, 0.999, 1.0):
            starts.append(np.clip(np.floor(np.quantile(peaks, q, axis=0)) + 1,
                                  1, 65535).astype(np.int32))
    counts = [[(x[:, j] >= t).sum(axis=1) for t in ts] for j, ts in enumerate(candidates)]
    top = -1
    for initial in starts:
        trial = initial.copy()
        votes = (x >= trial[None, :, None]).sum(axis=2)
        best = score(votes)
        for _ in range(4):
            start = best
            for j in range(5):
                for t, count in zip(candidates[j], counts[j]):
                    votes[:, j] = count
                    value = score(votes)
                    if value > best + 1e-12:
                        best = value
                        trial[j] = t
                votes[:, j] = (x[:, j] >= trial[j]).sum(axis=1)
            if best == start:
                break
        if best > top:
            top, thresholds = best, trial
    return np.repeat(thresholds, 10)


def ordinal_metrics(
    spikes: np.ndarray,
    target_bits: np.ndarray,
    target_classes: np.ndarray,
) -> dict[str, Any]:
    """Compute bit, ordinal-code and class metrics for a KNP output stream."""
    spikes = np.asarray(spikes, dtype=np.int64)
    target_bits = np.asarray(target_bits, dtype=np.int64)
    target_classes = np.asarray(target_classes, dtype=np.int64)
    spikes = ordinal_votes(spikes)
    if target_bits.shape != spikes.shape:
        raise ValueError("expected four logical target bits")
    pred_bits = (spikes > 0).astype(np.int64)
    bit_f1 = []
    bit_precision = []
    bit_recall = []
    bit_accuracy = []
    for j in range(4):
        p = pred_bits[:, j]
        y = target_bits[:, j]
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        bit_f1.append(_safe_div(2 * tp, 2 * tp + fp + fn))
        bit_precision.append(precision)
        bit_recall.append(recall)
        bit_accuracy.append(float((p == y).mean()))

    # Ordinal code b1..b4 must be non-increasing; report violations before closing gaps.
    valid = np.all(pred_bits[:, :-1] >= pred_bits[:, 1:], axis=1)
    pred_classes = decode_ordinal(pred_bits)
    return {
        **_class_metrics(pred_classes, target_classes),
        "bit_f1": bit_f1,
        "bit_precision": bit_precision,
        "bit_recall": bit_recall,
        "bit_accuracy": bit_accuracy,
        "bit_pred_rate": [float(pred_bits[:, j].mean()) for j in range(4)],
        "bit_target_rate": [float(target_bits[:, j].mean()) for j in range(4)],
        "exact_bit_code_accuracy": float(np.all(pred_bits == target_bits, axis=1).mean()),
        "valid_ordinal_code_share": float(valid.mean()),
        "invalid_code_share": float((~valid).mean()),
    }


def _class_metrics(pred_classes, target_classes):
    class_f1 = []
    class_precision = []
    class_recall = []
    confusion = np.zeros((5, 5), dtype=np.int64)
    for actual, predicted in zip(target_classes.tolist(), pred_classes.tolist()):
        confusion[actual, predicted] += 1
    for c in range(5):
        tp = int(confusion[c, c])
        fp = int(confusion[:, c].sum() - tp)
        fn = int(confusion[c, :].sum() - tp)
        class_precision.append(_safe_div(tp, tp + fp))
        class_recall.append(_safe_div(tp, tp + fn))
        class_f1.append(_safe_div(2 * tp, 2 * tp + fp + fn))

    baseline_counts = np.bincount(target_classes, minlength=5)
    n = len(target_classes)
    baseline_tp = int(baseline_counts[0])
    baseline_fp = int(n - baseline_tp)
    baseline_f0 = _safe_div(2 * baseline_tp, 2 * baseline_tp + baseline_fp)
    return {
        "n_samples": int(n),
        "class_accuracy": float((pred_classes == target_classes).mean()),
        "class_f1": class_f1,
        "class_precision": class_precision,
        "class_recall": class_recall,
        "class_f1_3": class_f1[3],
        "class_f1_4": class_f1[4],
        "macro_f1": float(np.mean(class_f1)),
        "confusion_matrix": confusion.tolist(),
        "zero_baseline": {
            "description": "always predict class 0 (0000)",
            "macro_f1": float(baseline_f0 / 5.0),
            "class_accuracy": float(baseline_counts[0] / n),
            "f1_0": float(baseline_f0),
        },
    }


def binary_metrics(spikes: np.ndarray, target_bits: np.ndarray) -> dict[str, Any]:
    """Compute binary threshold metrics for stage 1."""
    pred = (np.asarray(spikes)[:, 0] > 0).astype(np.int64)
    y = np.asarray(target_bits)[:, 0].astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    n = len(y)
    baseline_acc = float((y == 0).mean())
    return {
        "n_samples": int(n),
        "threshold_c": STAGE1_THRESHOLD_C,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": float((pred == y).mean()),
        "pred_rate": float(pred.mean()),
        "target_rate": float(y.mean()),
        "confusion_matrix": [[int(((y == a) & (pred == b)).sum()) for b in (0, 1)] for a in (0, 1)],
        "zero_baseline": {
            "description": "always predict negative (0)",
            "f1": 0.0,
            "accuracy": baseline_acc,
        },
    }


def compute_metrics(
    spikes: np.ndarray,
    target_bits: np.ndarray,
    target_classes: np.ndarray,
) -> dict[str, Any]:
    if spikes.shape[1] == 50:
        votes = column_votes(spikes)
        peaks = votes.max(axis=1)
        return {
            **_class_metrics(votes.argmax(axis=1), target_classes),
            "silence": float((peaks == 0).mean()),
            "active_ties": float(((peaks > 0) & ((votes == peaks[:, None]).sum(1) > 1)).mean()),
        }
    if spikes.shape[1] in (4, 32):
        return ordinal_metrics(spikes, target_bits, target_classes)
    if spikes.shape[1] == 1:
        return binary_metrics(spikes, target_bits)
    raise ValueError("supported heads: binary, ordinal 4x1/4x8, class WTA 5x10")


def predict_bits_from_potential(
    potentials: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    thresholds = np.asarray(thresholds, dtype=np.float64)
    return (np.asarray(potentials, dtype=np.float64) >= thresholds[None, :]).astype(np.uint8)


def _f1_from_bits(pred: np.ndarray, y: np.ndarray) -> float:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return _safe_div(2 * tp, 2 * tp + fp + fn)


def _macro_f1_from_bits(pred_bits: np.ndarray, target_bits: np.ndarray) -> float:
    pred_cls = decode_ordinal(pred_bits)
    true_cls = target_bits.sum(axis=1)
    f1s = []
    for c in range(5):
        tp = int(((pred_cls == c) & (true_cls == c)).sum())
        fp = int(((pred_cls == c) & (true_cls != c)).sum())
        fn = int(((pred_cls != c) & (true_cls == c)).sum())
        f1s.append(_safe_div(2 * tp, 2 * tp + fp + fn))
    return float(np.mean(f1s))


def _invalid_code_share_from_bits(pred_bits: np.ndarray) -> float:
    if pred_bits.ndim != 2 or pred_bits.shape[1] != 4:
        return 0.0
    valid = np.all(pred_bits[:, :-1] >= pred_bits[:, 1:], axis=1)
    return float(np.mean(~valid))


def select_thresholds(
    potentials: np.ndarray,
    target_bits: np.ndarray,
    *,
    n_outputs: int | None = None,
    invalid_code_penalty: float = 1.0,
) -> np.ndarray:
    """Choose integer head activation thresholds on calibration potentials.

    KNP AltAILIF activation thresholds are integer ``uint16`` values.  For
    four-bit ordinal output we maximize calibration macro-F1 minus an explicit
    penalty on invalid non-monotone ordinal codes by deterministic coordinate
    ascent from per-bit F1 optima.  For stage 1 we maximize F1 of the single
    binary bit.
    """
    if invalid_code_penalty < 0:
        raise ValueError("invalid_code_penalty must be >= 0")
    potentials = np.asarray(potentials, dtype=np.float64)
    target_bits = np.asarray(target_bits, dtype=np.int64)
    if n_outputs is None:
        n_outputs = target_bits.shape[1]
    if potentials.shape[1] == 50:
        return select_column_thresholds(potentials, target_bits)
    if potentials.shape[1] == 32 and n_outputs in (4, 32):
        logical = select_thresholds(ordinal_votes(potentials), target_bits,
                                    n_outputs=4, invalid_code_penalty=invalid_code_penalty)
        return np.repeat(logical, 8)
    if potentials.shape[1] != n_outputs or target_bits.shape[1] != n_outputs:
        raise ValueError("potential/target output count mismatch")
    candidates: list[np.ndarray] = []
    for j in range(n_outputs):
        upper = int(math.ceil(float(np.max(potentials[:, j])))) + 1
        upper = max(upper, 2)
        candidates.append(np.arange(1, upper + 1, dtype=np.int64))

    thresholds = np.ones(n_outputs, dtype=np.int64)
    for j in range(n_outputs):
        best_f1 = -1.0
        best_t = 1
        for t in candidates[j]:
            pred = (potentials[:, j] >= t).astype(np.int64)
            f1 = _f1_from_bits(pred, target_bits[:, j])
            if f1 > best_f1:
                best_f1 = f1
                best_t = int(t)
        thresholds[j] = best_t

    if n_outputs == 4:
        def score(ths: np.ndarray) -> float:
            pred = predict_bits_from_potential(potentials, ths)
            macro = _macro_f1_from_bits(pred, target_bits)
            invalid = _invalid_code_share_from_bits(pred)
            return macro - invalid_code_penalty * invalid

        current = score(thresholds)
        for _ in range(4):
            improved = False
            for j in range(4):
                best_score = current
                best_t = int(thresholds[j])
                for t in candidates[j]:
                    trial = thresholds.copy()
                    trial[j] = int(t)
                    value = score(trial)
                    if value > best_score + 1e-12:
                        best_score = value
                        best_t = int(t)
                if best_t != thresholds[j] and best_score > current + 1e-12:
                    thresholds[j] = best_t
                    current = best_score
                    improved = True
            if not improved:
                break
    return thresholds.astype(np.int32)


def weight_statistics(weights: np.ndarray) -> dict[str, Any]:
    weights = np.asarray(weights, dtype=np.float64)
    return {
        "shape": list(weights.shape),
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean": float(weights.mean()),
        "std": float(weights.std()),
        "mean_per_output": weights.mean(axis=0).tolist(),
        "min_per_output": weights.min(axis=0).tolist(),
        "max_per_output": weights.max(axis=0).tolist(),
        "nonzero": int(np.count_nonzero(weights)),
        "exact_zero": int(np.count_nonzero(weights == 0.0)),
        "unique_rounded_6": int(np.unique(np.round(weights, 6)).size),
    }


def count_changed_synapses(before: np.ndarray, after: np.ndarray, eps: float = 1e-7) -> int:
    return int((np.abs(np.asarray(after) - np.asarray(before)) > eps).sum())
