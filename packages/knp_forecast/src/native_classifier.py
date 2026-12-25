"""Native KNP classifier scaffold for CPU learning.

The module keeps data preparation and the fixed 84-metric memory topology in
Python, while the trainable ``memory -> class_head`` projection is created as
a KNP ``SynapticResourceSTDPDeltaSynapseProjection``.  It deliberately does
not claim supervised learning: KNP 2.0 exposes STDP and dopamine/resource
parameters, but no label channel in the installed Python API.  The teacher
stream is therefore serialized and scheduled by the caller as an experiment
boundary until the label-aware mechanism is confirmed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
                {"id": i, "name": name}
                for i, name in enumerate(ORDINAL_NAMES)
            ],
        }


def cpu_temperature(values: np.ndarray, metrics: tuple[str, ...], names: tuple[str, ...]) -> np.ndarray:
    """Aggregate available CPU temperature columns row by row."""
    values = np.asarray(values, dtype=np.float64)
    positions = [metrics.index(name) for name in names]
    selected = values[:, positions]
    valid = np.isfinite(selected)
    count = valid.sum(axis=1)
    total = np.where(valid, selected, 0.0).sum(axis=1)
    if np.any(count == 0):
        raise ValueError("a row has no finite CPU temperature metric")
    return total / count


def make_target(values: np.ndarray, metrics: tuple[str, ...], definition: TargetDefinition) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return temperature, next minute delta and class/teacher labels."""
    temperature = cpu_temperature(values, metrics, definition.temperature_metrics)
    delta = temperature[1:] - temperature[:-1]
    classes = np.searchsorted(np.asarray(definition.thresholds_c), delta, side="right").astype(np.int8)
    teacher = np.stack([delta >= threshold for threshold in definition.thresholds_c], axis=1)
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
    """Persist the host side package consumed by native KNP training."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=2) + "\n")
    (output / "target_definition.json").write_text(json.dumps(definition.to_dict(), indent=2) + "\n")
    (output / "class_counts.json").write_text(json.dumps(class_counts(classes), indent=2) + "\n")
    np.savez_compressed(
        output / f"{split}_events.npz",
        input_spikes=np.asarray(input_spikes, dtype=np.uint8),
        classes=np.asarray(classes, dtype=np.int8),
        teacher=np.asarray(teacher, dtype=np.uint8),
    )


def prepare_native_events(split: Any, rows: slice, definition: TargetDefinition) -> dict[str, Any]:
    """Prepare chronological events from the repository's ``forecast_data.Split``.

    Encoder fitting is restricted to ``rows``. The final input minute has no
    target and is dropped, so every saved input row has exactly one teacher
    label for the following minute.
    """
    from telemetry_encoder import TelemetryEncoder
    from forecast_data import encode_split, rows_as_segment

    start, stop, _ = rows.indices(split.rows)
    if stop - start < 2:
        raise ValueError("native training segment needs at least two minutes")
    fit_segment = rows_as_segment(split, rows)
    encoder = TelemetryEncoder.fit([fit_segment], split.metrics)
    all_spikes = encode_split(encoder, split)
    values = split.values[start:stop]
    _, classes, teacher_bits = make_target(values, split.metrics, definition)
    return {
        "encoder": encoder,
        "input_spikes": all_spikes[start : stop - 1],
        "classes": classes,
        "teacher_bits": teacher_bits,
        "timestamps": split.timestamps[start : stop - 1],
    }


def _knp_imports() -> tuple[Any, ...]:
    try:
        from knp.base_framework import BackendLoader, Model, ModelExecutor, Network
        # AltAILIFPopulation and the STDP AltAILIF population are only exposed
        # by the private core module, not by knp.core (same as altai_hardware.py).
        from knp.core._knp_python_framework_core import (
            AltAILIFPopulation,
            SynapticResourceSTDPAltAILIFNeuronPopulation,
            SynapticResourceSTDPDeltaSynapseProjection,
            UID,
        )
        from knp.neuron_traits import AltAILIFNeuronParameters
        from knp.synapse_traits import (
            OutputType,
            SynapticResourceSTDPDeltaSynapseParameters,
            SynapticResourceSTDPDeltaSynapseRule,
        )
    except ImportError as exc:
        raise RuntimeError(
            "KNP Python extension is not importable. Use the KNP runtime image "
            "(ghcr.io/r0manb/datacenter-knp-runtime) or the .venv-knp interpreter "
            "with LD_LIBRARY_PATH pointing at docker/runtime/bin and libboost_python."
        ) from exc
    return (
        BackendLoader,
        Model,
        ModelExecutor,
        Network,
        SynapticResourceSTDPAltAILIFNeuronPopulation,
        AltAILIFPopulation,
        SynapticResourceSTDPDeltaSynapseProjection,
        UID,
        AltAILIFNeuronParameters,
        OutputType,
        SynapticResourceSTDPDeltaSynapseParameters,
        SynapticResourceSTDPDeltaSynapseRule,
    )


def build_native_head(
    n_memory: int = 336,
    n_outputs: int = 4,
    *,
    initial_weight: float = 1.0,
    min_weight: float = -255.0,
    max_weight: float = 255.0,
) -> dict[str, Any]:
    """Build a minimal KNP memory to plastic ordinal head network.

    The exact constructor shape is checked at runtime because the Boost.Python
    extension intentionally exposes incomplete signatures in its stubs.
    """
    if n_memory < 1 or n_outputs != 4:
        raise ValueError("v1 expects a positive memory size and four outputs")
    (
        _BackendLoader, _Model, _ModelExecutor, Network,
        PlasticPopulation, AltAILIFPopulation, PlasticProjection, UID, NeuronParameters,
        OutputType, PlasticParameters, PlasticRule,
    ) = _knp_imports()

    def base_neuron(*, memory: bool) -> Any:
        p = NeuronParameters()
        p.activation_threshold = 1
        p.potential_leak = -1 if memory else 0
        p.potential_reset_value = 0
        p.negative_activation_threshold = 32767
        p.is_diff = False
        p.is_reset = not memory
        p.leak_rev = memory
        p.saturate = True
        p.do_not_save = not memory
        p.potential = 0.0
        return p

    # The memory is deliberately fixed in v1. Only the output population and
    # its incoming projection participate in native learning.
    memory = AltAILIFPopulation(lambda i: base_neuron(memory=True), n_memory)
    head = PlasticPopulation(lambda i: base_neuron(memory=False), n_outputs)
    network = Network(UID())
    network.add_population(memory)
    network.add_population(head)

    def synapse(index: int) -> tuple[Any, int, int]:
        pre = index // n_outputs
        post = index % n_outputs
        try:
            rule = PlasticRule(float(min_weight), float(max_weight), 0.0)
            params = PlasticParameters(float(initial_weight), 1, rule, OutputType.EXCITATORY)
        except Exception as exc:
            raise RuntimeError(
                "KNP 2.0 plastic synapse constructor differs from the expected "
                "(weight, delay, rule, output_type) API"
            ) from exc
        return params, pre, post

    projection = PlasticProjection(memory.uid, head.uid, synapse, n_memory * n_outputs)
    network.add_projection(projection)
    return {"network": network, "memory": memory, "head": head, "projection": projection}


def projection_weights(projection: Any) -> np.ndarray:
    """Read projection weights through the Boost.Python connection iterator."""
    weights: list[float] = []
    for connection in projection:
        params = connection[0] if isinstance(connection, tuple) else connection
        weights.append(float(params.weight))
    return np.asarray(weights, dtype=np.float32)


def native_api_report() -> dict[str, Any]:
    """Report what the installed KNP wheel exposes for stage 0."""
    report: dict[str, Any] = {
        "knp_cpu_backend": os.environ.get("KNP_CPU_BACKEND"),
        "plastic_population": "SynapticResourceSTDPAltAILIFNeuronPopulation",
        "plastic_projection": "SynapticResourceSTDPDeltaSynapseProjection",
        "learning_control": ["start_learning", "stop_learning"],
        "label_channel": False,
        "status": "plasticity_api_present_label_channel_unconfirmed",
    }
    try:
        objects = build_native_head(n_memory=2)
        report["projection_initial_weights"] = projection_weights(objects["projection"]).tolist()
        report["construction"] = "ok"
    except Exception as exc:  # runtime API diagnostics are part of the artifact
        report["construction"] = "failed"
        report["construction_error"] = f"{type(exc).__name__}: {exc}"
    return report
