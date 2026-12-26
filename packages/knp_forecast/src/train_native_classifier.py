"""Train the native KNP CPU heating-force classifier (stages 1-5).

All plastic weight updates are performed by the KNP CPU backend.  Python only
prepares host events, invokes the C++ KNP adapter, selects integer head
activation thresholds on fit/cal, and writes metrics/artifacts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import altai_hardware as ah
from forecast_data import encode_split, load_split, rows_as_segment
from native_classifier import (
    DEFAULT_BACKEND,
    KNP_VERSION,
    DEFAULT_NATIVE_RUNNER,
    REPO_ROOT,
    FixedMemory,
    STAGE1_THRESHOLD_C,
    TargetDefinition,
    build_fixed_hidden,
    build_fixed_memory,
    class_counts,
    column_rewards,
    compute_metrics,
    count_changed_synapses,
    default_cpu_temperature_metrics,
    encode_segment,
    load_revised_carry_memory,
    predict_bits_from_potential,
    print_metrics_summary,
    read_output_spikes,
    resolve_backend_path,
    resolve_native_runner,
    run_helper,
    runtime_env,
    select_direct_skip_inputs,
    select_thresholds,
    sparse_head_mask,
    weight_statistics,
    write_events,
    write_workdir,
)
from telemetry_encoder import MetricCode, TelemetryEncoder


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _stage_transform(
    stage: int, segment: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bits = np.asarray(segment["teacher_bits"], dtype=np.uint8)
    classes = np.asarray(segment["classes"], dtype=np.int64)
    if stage == 1:
        # delta_cpu_temp >= 3 C is ordinal bit b3.
        mask = np.asarray(bits[:, 2], dtype=np.uint8)
        return mask[:, None], (mask.astype(np.int8)), classes
    if stage == 2:
        return bits, classes.astype(np.int8), classes
    raise ValueError("stage must be 1 or 2")


def _memory_reference_spec(
    encoder: TelemetryEncoder, memory: FixedMemory
) -> ah.AltAINetworkSpec:
    pop = ah.AltAIPopulationSpec(
        name="memory",
        n_neurons=memory.n_memory,
        activation_threshold=memory.thresholds,
        potential_leak=memory.leaks,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=True,
        saturate=True,
        do_not_save=False,
    )
    proj = ah.AltAIProjectionSpec(
        name="input_to_memory",
        src_pop="input",
        dst_pop="memory",
        pre=memory.pre,
        post=memory.post,
        weight=memory.weight,
        delay=1,
    )
    return ah.AltAINetworkSpec(
        n_inputs=encoder.n_inputs,
        populations=[pop],
        projections=[proj],
        output_pop="memory",
        output_delay_ticks=1,
        ticks_per_sample=1,
    )


def _hidden_reference_spec(
    encoder: TelemetryEncoder,
    memory: FixedMemory,
    hidden: Any,
) -> ah.AltAINetworkSpec:
    mem_pop = ah.AltAIPopulationSpec(
        name="memory",
        n_neurons=memory.n_memory,
        activation_threshold=memory.thresholds,
        potential_leak=memory.leaks,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=True,
        saturate=True,
        do_not_save=False,
    )
    hid_pop = ah.AltAIPopulationSpec(
        name="hidden",
        n_neurons=hidden.n_hidden,
        activation_threshold=hidden.thresholds,
        potential_leak=hidden.leaks,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=False,
        saturate=True,
        do_not_save=True,
    )
    i2m = ah.AltAIProjectionSpec(
        name="input_to_memory",
        src_pop="input",
        dst_pop="memory",
        pre=memory.pre,
        post=memory.post,
        weight=np.asarray(memory.weight, dtype=np.int32),
        delay=1,
    )
    m2h = ah.AltAIProjectionSpec(
        name="memory_to_hidden",
        src_pop="memory",
        dst_pop="hidden",
        pre=hidden.pre,
        post=hidden.post,
        weight=np.rint(hidden.weight).astype(np.int32),
        delay=1,
    )
    return ah.AltAINetworkSpec(
        n_inputs=encoder.n_inputs,
        populations=[mem_pop, hid_pop],
        projections=[i2m, m2h],
        output_pop="hidden",
        output_delay_ticks=2,
        ticks_per_sample=1,
    )


def hardware_audit(
    memory: FixedMemory,
    weights: np.ndarray,
    thresholds: np.ndarray,
    encoder: TelemetryEncoder,
    potential_stats: dict[str, Any],
    skip_pre: np.ndarray | None = None,
    skip_post: np.ndarray | None = None,
    skip_weights: np.ndarray | None = None,
    hidden: Any | None = None,
    hidden_weights_matrix: np.ndarray | None = None,
    head_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit native float STDP weights against AltAI-2 constraints."""
    weights = np.asarray(weights, dtype=np.float64)
    n_outputs = weights.shape[1]
    if head_mask is None:
        head_mask = np.ones_like(weights, dtype=bool)
    skip_pre = np.asarray(skip_pre if skip_pre is not None else [], dtype=np.int64)
    skip_post = np.asarray(skip_post if skip_post is not None else [], dtype=np.int64)
    skip_dense = (
        np.asarray(skip_weights, dtype=np.float64)
        if skip_weights is not None
        else np.zeros((encoder.n_inputs, n_outputs), dtype=np.float64)
    )
    if skip_dense.shape != (encoder.n_inputs, n_outputs):
        raise ValueError("skip weights shape mismatch in hardware audit")
    memory_in_fanin = np.bincount(memory.post, minlength=memory.n_memory)
    skip_selected = [
        skip_dense[skip_pre[skip_post == j], j] if np.any(skip_post == j) else np.zeros(0)
        for j in range(n_outputs)
    ]
    skip_per_output = [int(row.size) for row in skip_selected]
    head_mags = [
        np.unique(np.round(np.abs(np.concatenate([weights[head_mask[:, j], j], skip_selected[j]])), 8))
        for j in range(n_outputs)
    ]
    unique_counts = [int(v.size) for v in head_mags]
    memory_unique = np.zeros(memory.n_memory, dtype=np.int32)
    for neuron in range(memory.n_memory):
        edges = np.flatnonzero(memory.post == neuron)
        memory_unique[neuron] = np.unique(np.abs(memory.weight[edges])).size
    all_plastic = np.concatenate(
        [weights[head_mask]] + [row.reshape(-1) for row in skip_selected if row.size]
    ) if any(row.size for row in skip_selected) else weights[head_mask]
    zero_weight_synapses = int(np.count_nonzero(all_plastic == 0.0))
    weights_are_integer = bool(np.all(all_plastic == np.round(all_plastic)))
    max_abs = float(np.abs(all_plastic).max()) if all_plastic.size else 0.0
    head_max_fanin = int(head_mask.sum(axis=0).max() + (max(skip_per_output) if skip_per_output else 0))
    hidden_pre = np.asarray(hidden.pre if hidden is not None else [], dtype=np.int64)
    hidden_post = np.asarray(hidden.post if hidden is not None else [], dtype=np.int64)
    if hidden_weights_matrix is not None and hidden is not None:
        hidden_matrix = np.asarray(hidden_weights_matrix, dtype=np.float64)
        hidden_weight = hidden_matrix[hidden_pre, hidden_post]
    else:
        hidden_weight = (
            np.asarray(hidden.weight, dtype=np.float64)
            if hidden is not None
            else np.zeros(0, dtype=np.float64)
        )
    hidden_unique = 0
    hidden_fanin = 0
    if hidden is not None and hidden.n_hidden > 0:
        hidden_fanin = int(np.bincount(hidden_post, minlength=hidden.n_hidden).max())
        per_hidden = [
            np.unique(np.abs(hidden_weight[hidden_post == neuron])).size
            for neuron in range(hidden.n_hidden)
        ]
        hidden_unique = int(max(per_hidden, default=0))
    checks = {
        "neuron_model_supported": True,
        "weights_integer": weights_are_integer,
        "within_8bit_weight_magnitude": max_abs <= ah.ALTAI_MAX_WEIGHT_MAG,
        "within_4_unique_weights_per_head_neuron": max(unique_counts, default=0)
        <= ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        "within_4_unique_weights_per_memory_neuron": int(memory_unique.max())
        <= ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        "no_exact_zero_weights": zero_weight_synapses == 0
        and (hidden is None or bool(np.all(hidden_weight != 0.0))),
        "memory_fan_in_within_512": int(memory_in_fanin.max()) <= ah.ALTAI_INPUTS_PER_CORE,
        "hidden_fan_in_within_512": hidden is None or hidden_fanin <= ah.ALTAI_INPUTS_PER_CORE,
        "within_4_unique_weights_per_hidden_neuron": hidden is None
        or hidden_unique <= ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        "head_fan_in_within_512": head_max_fanin <= ah.ALTAI_INPUTS_PER_CORE,
        "potential_leak_in_bias_range": bool(
            np.all(memory.leaks >= ah.ALTAI_BIAS_MIN)
            and np.all(memory.leaks <= ah.ALTAI_BIAS_MAX)
            and -32768 <= 0 <= 32767
        ),
        "activation_threshold_in_uint16": bool(
            np.all(memory.thresholds >= 1)
            and np.all(memory.thresholds <= 65535)
            and np.all(thresholds >= 1)
            and np.all(thresholds <= 65535)
        ),
        "potentials_within_int16": bool(potential_stats.get("within_16bit_potential", False)),
    }
    passed = all(checks.values())
    reasons = []
    if not checks["weights_integer"]:
        reasons.append("KNP CPU resource-STDP produced floating-point weights, not integers")
    if not checks["within_4_unique_weights_per_head_neuron"]:
        reasons.append(
            f"head has up to {max(unique_counts, default=0)} unique weight magnitudes per neuron (limit 4)"
        )
    if not checks["no_exact_zero_weights"]:
        reasons.append(f"{zero_weight_synapses} plastic weights are exactly zero")
    return {
        "neuron_model": "AltAILIF + SynapticResourceSTDPAltAILIF",
        "total_neurons": int(memory.n_memory + (hidden.n_hidden if hidden is not None else 0) + n_outputs),
        "total_synapses": int(
            memory.pre.size
            + (hidden.pre.size if hidden is not None else 0)
            + head_mask.sum()
            + skip_pre.size
        ),
        "memory_neurons": int(memory.n_memory),
        "hidden_neurons": int(hidden.n_hidden) if hidden is not None else 0,
        "head_neurons": int(n_outputs),
        "input_lines": int(encoder.n_inputs),
        "max_abs_head_weight": max_abs,
        "head_unique_abs_weights_per_neuron": unique_counts,
        "memory_unique_abs_weights_max": int(memory_unique.max()),
        "memory_max_fan_in": int(memory_in_fanin.max()),
        "hidden_max_fan_in": hidden_fanin,
        "hidden_unique_abs_weights_max": hidden_unique,
        "head_max_fan_in": head_max_fanin,
        "direct_skip_synapses": int(skip_pre.size),
        "direct_skip_fanin_per_output": skip_per_output,
        "exact_zero_head_synapses": zero_weight_synapses,
        "potential_stats": potential_stats,
        "head_potential_min": potential_stats.get("head_min_potential_before_threshold"),
        "head_potential_max": potential_stats.get("head_max_potential_before_threshold"),
        "checks": checks,
        "passed": passed,
        "status": "static_checks_passed" if passed else "cpu_prototype_not_altai_ready",
        "altai_spec_exported": False,
        "reasons": reasons,
        "notes": (
            "KNP 2.0 CPU resource STDP updates float weights and does not quantize "
            "inside the learning loop. Per plan section 9 this run is therefore a "
            "native CPU prototype; a separate AltAI quantization/calibration step "
            "would be required before physical hardware deployment."
        ),
    }


def _read_mem_spikes(path: Path, n_samples: int, n_memory: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    expected = n_samples * n_memory
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {data.size}")
    return data.reshape(n_samples, n_memory)


def _model_metrics_for_split(
    stage: int,
    split_name: str,
    workdir: Path,
    weights_path: Path,
    weights: np.ndarray,
    thresholds: np.ndarray,
    events_path: Path,
    bits: np.ndarray,
    classes: np.ndarray,
    memory_spec: ah.AltAINetworkSpec,
    input_spikes: np.ndarray,
    skip_weights: np.ndarray | None = None,
    hidden: Any | None = None,
    hidden_spec: ah.AltAINetworkSpec | None = None,
    hidden_weights: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    spikes_path = workdir / f"{split_name}_final.u8"
    t0 = time.perf_counter()
    run_helper(
        ["eval", workdir, weights_path, events_path, spikes_path]
    )
    elapsed = time.perf_counter() - t0
    spikes = read_output_spikes(spikes_path, len(bits), weights.shape[1])
    mem_path = Path(str(spikes_path) + ".mem.u8")
    mem_spikes = _read_mem_spikes(mem_path, len(bits), memory_spec.population("memory").n_neurons)
    if hidden is not None:
        pre_spikes = _read_mem_spikes(
            Path(str(spikes_path) + ".hidden.u8"), len(bits), hidden.n_hidden
        )
    else:
        pre_spikes = mem_spikes
    # KNP CPU readout vs exact NumPy reference on the same KNP pre-head spikes
    # plus the optional direct input -> head plastic projection.
    head_potentials = pre_spikes.astype(np.float64) @ weights.astype(np.float64)
    if skip_weights is not None:
        head_potentials = head_potentials + (
            np.asarray(input_spikes, dtype=np.float64) @ np.asarray(skip_weights, dtype=np.float64)
        )
    ref_from_knp_mem = predict_bits_from_potential(head_potentials, thresholds)
    readout_mismatches = int(np.count_nonzero(spikes != ref_from_knp_mem))
    # KNP memory spikes vs NumPy AltAILIF reference simulation.
    numpy_mem_spikes, mem_stats = ah.simulate_altai_network(memory_spec, input_spikes)
    memory_mismatches = int(np.count_nonzero(mem_spikes.astype(bool) != numpy_mem_spikes))
    hidden_mismatches = None
    if hidden is not None and hidden_spec is not None:
        numpy_hidden_spikes, potential_stats = ah.simulate_altai_network(hidden_spec, input_spikes)
        hidden_mismatches = int(np.count_nonzero(pre_spikes.astype(bool) != numpy_hidden_spikes))
    elif hidden is not None and hidden_weights is not None:
        hidden_potentials = mem_spikes.astype(np.float32) @ hidden_weights.astype(np.float32)
        hidden_potentials += hidden.leaks.astype(np.float32)
        numpy_hidden_spikes = hidden_potentials >= hidden.thresholds
        hidden_mismatches = int(np.count_nonzero(pre_spikes.astype(bool) != numpy_hidden_spikes))
        potential_stats = mem_stats
    else:
        potential_stats = mem_stats
    if hidden is not None and hidden_mismatches is None:
        raise RuntimeError(f"Hidden reference was not evaluated for {split_name}")
    if readout_mismatches or memory_mismatches or (hidden_mismatches is not None and hidden_mismatches):
        raise RuntimeError(f"KNP reference mismatch in {split_name}: readout={readout_mismatches}, memory={memory_mismatches}, hidden={hidden_mismatches}")
    potential_stats = dict(potential_stats)
    head_min = float(head_potentials.min()) if head_potentials.size else 0.0
    head_max = float(head_potentials.max()) if head_potentials.size else 0.0
    potential_stats.update(
        {
            "head_min_potential_before_threshold": head_min,
            "head_max_potential_before_threshold": head_max,
            "head_within_16bit_potential": bool(
                head_min >= ah.ALTAI_POTENTIAL_MIN and head_max <= ah.ALTAI_POTENTIAL_MAX
            ),
        }
    )
    potential_stats["within_16bit_potential"] = bool(
        potential_stats.get("within_16bit_potential", False)
        and potential_stats["head_within_16bit_potential"]
    )
    metrics = compute_metrics(spikes, bits, classes)
    metrics["knp_vs_numpy_readout_mismatches"] = readout_mismatches
    metrics["knp_memory_vs_numpy_mismatches"] = memory_mismatches
    if hidden_mismatches is not None:
        metrics["knp_hidden_vs_numpy_mismatches"] = hidden_mismatches
    metrics["knp_eval_seconds"] = elapsed
    metrics["knp_us_per_sample"] = 1e6 * elapsed / max(len(bits), 1)
    metrics["potential_stats"] = potential_stats
    np.savez_compressed(
        workdir.parent / "eval" / f"{split_name}_output_spikes.npz",
        output_spikes=spikes,
        target_bits=bits,
        target_classes=classes,
        knp_memory_spikes=mem_spikes,
    )
    return metrics, potential_stats, elapsed


def _make_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--data-dir", default="data/train_test_20-03")
    parser.add_argument("--output", required=True)
    parser.add_argument("--column-winners", type=int, choices=(2, 10),
                        help="5x10 class head, reward top 2 or all 10 per target column")
    parser.add_argument("--head-fanin", type=int, default=0,
                        help="random memory inputs per population neuron (0 for dense)")
    parser.add_argument("--population-size", type=int, choices=(1, 8), default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend-path", default=None)
    parser.add_argument("--runner-path", default=None)
    parser.add_argument("--dopamine-weight", type=float, default=0.005)
    parser.add_argument("--teacher-force-weight", type=float, default=500.0)
    parser.add_argument("--initial-weight", type=float, default=0.0)
    parser.add_argument("--w-min", type=float, default=-1.0)
    parser.add_argument("--w-max", type=float, default=1.0)
    parser.add_argument("--fit-fraction", type=float, default=0.6)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--memory-source",
        choices=("deterministic", "revised_carry"),
        default="deterministic",
        help="fixed memory initialisation: deterministic v1 or verified Revised Carry export",
    )
    parser.add_argument(
        "--memory-spec",
        default="runs/pure_altai_84_v2_revised_carry/altai_spec.npz",
        help="altai_spec.npz for --memory-source revised_carry",
    )
    parser.add_argument(
        "--skip-fanin",
        type=int,
        default=0,
        help="number of fit-selected direct input -> head plastic lines per output (0 disables)",
    )
    parser.add_argument(
        "--hidden-neurons",
        type=int,
        default=0,
        help="fixed AltAILIF hidden reservoir neurons between memory and head (0 disables)",
    )
    parser.add_argument("--hidden-fanin", type=int, default=8)
    parser.add_argument("--hidden-threshold", type=int, default=2)
    parser.add_argument("--hidden-seed", type=int, default=0)
    parser.add_argument(
        "--hidden-trainable",
        action="store_true",
        help="make memory -> hidden plastic resource-STDP and train it in a staged KNP phase",
    )
    parser.add_argument(
        "--hidden-epochs",
        type=int,
        default=3,
        help="number of staged hidden-training epochs when --hidden-trainable is set",
    )
    parser.add_argument(
        "--hidden-dopamine-weight",
        type=float,
        default=None,
        help="teacher DOPAMINE weight for hidden layer (defaults to --dopamine-weight)",
    )
    parser.add_argument(
        "--hidden-initial-weight",
        type=float,
        default=0.0,
        help="initial weight on selected memory->hidden synapses when hidden is trainable",
    )
    parser.add_argument(
        "--invalid-code-penalty",
        type=float,
        default=1.0,
        help="penalty on invalid non-monotone ordinal codes in calibration threshold selection",
    )
    return parser.parse_args()


def main() -> int:
    args = _make_args()
    if args.column_winners:
        if args.population_size != 1:
            raise ValueError("column head and ordinal population are mutually exclusive")
        args.population_size = 10
    if args.head_fanin and args.population_size not in (8, 10):
        raise ValueError("--head-fanin requires --population-size 8 or --column-winners")
    if args.population_size > 1 and (args.stage != 2 or args.hidden_neurons or args.skip_fanin):
        raise ValueError("population head requires stage 2 with direct memory-to-head projection")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.fit_fraction <= 0 or args.val_fraction <= 0 or args.fit_fraction + args.val_fraction >= 1:
        raise ValueError("fit+val fractions must be in (0, 1)")

    np.random.seed(args.seed)
    root = Path(args.output)
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    workdir = root / "knp_workdir"
    workdir.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend_path(args.backend_path)
    runner = resolve_native_runner(args.runner_path)

    data_dir = Path(args.data_dir).resolve()
    train = load_split(data_dir, "train")
    test = load_split(data_dir, "test")
    metrics_names = train.metrics
    temp_metrics = default_cpu_temperature_metrics(metrics_names)
    definition = TargetDefinition(temp_metrics)

    n_train = train.rows
    fit_end = int(round(args.fit_fraction * n_train))
    val_start = n_train - int(round(args.val_fraction * n_train))
    if not (2 <= fit_end < val_start < n_train):
        raise ValueError("invalid chronological split boundaries")
    split_rows = {
        "fit": slice(0, fit_end),
        "cal": slice(fit_end, val_start),
        "val": slice(val_start, n_train),
        "test": slice(0, test.rows),
    }
    # Match the verified Revised Carry encoder (1289 lines) using fit+cal
    # rows only; val and test are never used for encoder fitting.
    encoder_rows = slice(split_rows["fit"].start, split_rows["cal"].stop)
    encoder_segment = rows_as_segment(train, encoder_rows)
    base_encoder = TelemetryEncoder.fit(
        [encoder_segment],
        metrics_names,
        n_level_neurons=16,
        delta_quantiles=(0.1, 0.5, 0.8, 0.95),
    )
    encoder = TelemetryEncoder(
        [
            MetricCode(
                code.name,
                code.centers,
                tuple(sorted(set(code.delta_thresholds))),
            )
            for code in base_encoder.codes
        ],
        field_radius=base_encoder.field_radius,
        delta_tolerance=base_encoder.delta_tolerance,
    )
    if args.memory_source == "deterministic":
        memory = build_fixed_memory(encoder)
        memory_meta = {
            "source": "deterministic_v1",
            "memory_neurons": int(memory.n_memory),
            "memory_synapses": int(memory.pre.size),
            "negative_activation_threshold": 32767,
            "note": "4 deterministic AltAILIF memory neurons per metric on own delta lines",
        }
    else:
        spec_path = Path(args.memory_spec)
        if not spec_path.is_absolute():
            spec_path = (REPO_ROOT / spec_path).resolve()
        memory, memory_meta = load_revised_carry_memory(
            encoder,
            spec_path,
            reference_encoder_path=spec_path.parent / "encoder.json",
        )
    if args.skip_fanin < 0:
        raise ValueError("--skip-fanin must be >= 0")
    if args.invalid_code_penalty < 0:
        raise ValueError("--invalid-code-penalty must be >= 0")
    if args.hidden_neurons < 0:
        raise ValueError("--hidden-neurons must be >= 0")
    if args.hidden_trainable and args.hidden_neurons < 1:
        raise ValueError("--hidden-trainable requires --hidden-neurons >= 1")
    if args.hidden_trainable and args.hidden_epochs < 1:
        raise ValueError("--hidden-epochs must be >= 1")
    hidden = None
    if args.hidden_neurons > 0:
        if args.hidden_fanin < 1 or args.hidden_fanin > memory.n_memory:
            raise ValueError("--hidden-fanin must be in [1, n_memory]")
        if args.hidden_threshold < 1:
            raise ValueError("--hidden-threshold must be >= 1")
        hidden = build_fixed_hidden(
            memory,
            n_hidden=args.hidden_neurons,
            fanin=args.hidden_fanin,
            threshold=args.hidden_threshold,
            leak=0,
            seed=args.hidden_seed,
        )
        hidden_meta = {
            "enabled": True,
            "n_neurons": hidden.n_hidden,
            "fanin_from_memory": args.hidden_fanin,
            "threshold": args.hidden_threshold,
            "leak": 0,
            "seed": args.hidden_seed,
            "synapses": int(hidden.pre.size),
            "do_not_save": True,
            "leak_rev": False,
            "trainable": bool(args.hidden_trainable),
            "hidden_epochs": int(args.hidden_epochs) if args.hidden_trainable else 0,
            "weights": (
                "trainable SynapticResourceSTDPDeltaSynapse memory -> hidden"
                if args.hidden_trainable
                else "fixed +1 sparse co-activation projection"
            ),
            "note": (
                "Staged native KNP training: hidden phase uses teacher DOPAMINE per bit group, "
                "then frozen hidden feeds head phase"
                if args.hidden_trainable
                else "Fixed AltAILIF reservoir; only hidden -> class_head is trained in KNP"
            ),
        }
    else:
        hidden_meta = {"enabled": False, "n_neurons": 0, "synapses": 0, "note": "no hidden layer"}
    _json_write(root / "hidden_source.json", hidden_meta)
    plastic_pre_count = hidden.n_hidden if hidden is not None else memory.n_memory
    max_skip_fanin = ah.ALTAI_INPUTS_PER_CORE - int(plastic_pre_count)
    if args.skip_fanin > max_skip_fanin:
        raise ValueError(
            f"--skip-fanin {args.skip_fanin} exceeds hardware fan-in budget {max_skip_fanin} "
            f"after {plastic_pre_count} pre-head synapses per head neuron"
        )
    n_outputs = 50 if args.column_winners else (1 if args.stage == 1 else 4 * args.population_size)
    memory_spec = _memory_reference_spec(encoder, memory)
    hidden_spec = (
        _hidden_reference_spec(encoder, memory, hidden) if hidden is not None else None
    )

    segments: dict[str, dict[str, Any]] = {}
    transformed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, split, rows in (
        ("fit", train, split_rows["fit"]),
        ("cal", train, split_rows["cal"]),
        ("val", train, split_rows["val"]),
        ("test", test, split_rows["test"]),
    ):
        seg = encode_segment(encoder, split, rows, definition)
        bits, target_classes, _ = _stage_transform(args.stage, seg)
        if args.column_winners:
            bits = np.eye(5, dtype=np.uint8)[target_classes]
        segments[name] = seg
        transformed[name] = (bits, target_classes, seg["classes"])
        teacher_bits = np.repeat(bits, args.population_size, axis=1)
        write_events(
            workdir / f"{name}_events.txt",
            seg["input_spikes"],
            teacher_bits,
        )
        np.savez_compressed(
            root / f"{name}_events.npz",
            input_spikes=np.asarray(seg["input_spikes"], dtype=np.uint8),
            teacher_bits=teacher_bits.astype(np.uint8),
            target_bits=bits.astype(np.uint8),
            classes=target_classes.astype(np.int8),
            timestamps=seg["timestamps"],
        )

    # Host-side metadata and class distribution.
    _json_write(root / "encoder.json", encoder.to_dict())
    target_definition = definition.to_dict()
    target_definition.update(
        {
            "stage": args.stage,
            "stage_task": (
                f"binary delta_cpu_temp >= {STAGE1_THRESHOLD_C} C"
                if args.stage == 1
                else ("5x10 class WTA" if args.column_winners else "four-bit ordinal delta_cpu_temp thresholds")
            ),
            "split_rows": {name: [rows.start, rows.stop] for name, rows in split_rows.items()},
            "split_policy": "chronological fit/cal/val from train; test is external holdout",
            "encoder_fit_rows": [encoder_rows.start, encoder_rows.stop],
            "encoder_fit_policy": (
                f"fit+cal rows (first {encoder_rows.stop} train rows); "
                f"val/test untouched; Revised Carry {encoder.n_inputs} lines"
            ),
            "class_boundary_decision": (
                "Five classes retained. Class 4 has "
                f"{int((segments['fit']['classes'] == 4).sum())} fit and "
                f"{int((segments['cal']['classes'] == 4).sum())} cal windows."
                if args.stage == 2
                else "Binary stage 1 uses ordinal bit b3 (delta_cpu_temp >= 3 C)."
            ),
            "temperature_metrics_count": len(temp_metrics),
        }
    )
    _json_write(root / "target_definition.json", target_definition)
    _json_write(root / "memory_source.json", memory_meta)
    class_counts_payload = {
        "fit": class_counts(segments["fit"]["classes"]),
        "cal": class_counts(segments["cal"]["classes"]),
        "val": class_counts(segments["val"]["classes"]),
        "test": class_counts(segments["test"]["classes"]),
    }
    if args.stage == 2:
        for name in ("fit", "cal", "val", "test"):
            bits = transformed[name][0]
            class_counts_payload[f"{name}_bit_positive"] = {
                f"b{j + 1}": int(bits[:, j].sum()) for j in range(bits.shape[1])
            }
    _json_write(root / "class_counts.json", class_counts_payload)

    initial_weights = np.full(
        (plastic_pre_count, n_outputs), args.initial_weight, dtype=np.float32
    )
    if args.population_size > 1:
        # Break within-group symmetry without any host-side weight updates.
        jitter = np.random.default_rng(args.seed).uniform(-0.05, 0.05, initial_weights.shape)
        initial_weights[:] = np.clip(initial_weights + jitter, args.w_min, args.w_max)
    head_mask = np.ones_like(initial_weights, dtype=bool)
    if args.head_fanin:
        head_mask = sparse_head_mask(plastic_pre_count, n_outputs, args.head_fanin, args.seed)
        initial_weights[~head_mask] = 0
        head_mask.astype(np.uint8).tofile(workdir / "head_mask.u8")
    fit_bits = np.repeat(transformed["fit"][0], args.population_size, axis=1).astype(np.float64)
    p_bits = np.maximum(fit_bits.mean(axis=0), 1e-9)
    hidden_d_h = None
    hidden_dopa_w = None
    hidden_init_weights = np.zeros(
        (memory.n_memory, hidden.n_hidden if hidden is not None else 0), dtype=np.float32
    )
    if hidden is not None and args.hidden_trainable:
        hidden_dopa_value = (
            args.dopamine_weight
            if args.hidden_dopamine_weight is None
            else args.hidden_dopamine_weight
        )
        hidden_init_weights[hidden.pre, hidden.post] = float(args.hidden_initial_weight)
        group_ids = np.minimum(
            n_outputs - 1,
            (np.arange(hidden.n_hidden, dtype=np.int64) * n_outputs)
            // hidden.n_hidden,
        )
        hidden_dopa_w = np.full(
            hidden.n_hidden, hidden_dopa_value, dtype=np.float32
        )
        hidden_d_h = (-p_bits[group_ids] * hidden_dopa_w).astype(np.float32)
        hidden_meta["group_ids"] = group_ids.tolist()
        hidden_meta["group_size"] = int(hidden.n_hidden // n_outputs)
        hidden_meta["hidden_d_h"] = hidden_d_h.tolist()
        hidden_meta["hidden_dopamine_weight"] = hidden_dopa_w.tolist()
        hidden_meta["teacher_dopamine_delay"] = 2
        hidden_meta["teacher_excitatory_delay"] = 2
        hidden_meta["teacher_force_weight"] = float(args.teacher_force_weight)
        hidden_meta["initial_weight_on_selected_synapses"] = float(args.hidden_initial_weight)
        _json_write(root / "hidden_source.json", hidden_meta)
    output_delay = 3 if hidden is not None else 2
    if args.skip_fanin > 0:
        skip_meta = select_direct_skip_inputs(
            segments["fit"]["input_spikes"], transformed["fit"][0], args.skip_fanin
        )
        skip_pre = skip_meta["pre"]
        skip_post = skip_meta["post"]
        skip_init_weights = np.zeros(
            (encoder.n_inputs, n_outputs), dtype=np.float32
        )
        skip_selection_meta = {
            "enabled": True,
            "fanin_per_output": int(skip_meta["fanin"]),
            "selection": skip_meta["selection"],
            "fit_only": True,
            "delay_ticks": output_delay,
            "synapses": int(len(skip_pre)),
            "head_total_fanin_memory_plus_skip": int(plastic_pre_count + skip_meta["fanin"]),
            "pre": skip_pre.tolist(),
            "post": skip_post.tolist(),
            "note": (
                "Direct input -> class_head plastic lines selected by absolute "
                "Pearson correlation on fit only, respecting AltAI fan-in <= 512 "
                "together with pre-head synapses."
            ),
        }
    else:
        skip_pre = np.zeros(0, dtype=np.int32)
        skip_post = np.zeros(0, dtype=np.int32)
        skip_init_weights = np.zeros((encoder.n_inputs, n_outputs), dtype=np.float32)
        skip_selection_meta = {
            "enabled": False,
            "fanin_per_output": 0,
            "synapses": 0,
            "note": "direct input -> head skip path disabled (v1 architecture)",
        }
    _json_write(root / "direct_skip.json", skip_selection_meta)
    skip_selected_mask = np.zeros((encoder.n_inputs, n_outputs), dtype=bool)
    if len(skip_pre):
        skip_selected_mask[skip_pre, skip_post] = True
    hidden_selected_mask = np.zeros(hidden_init_weights.shape, dtype=bool)
    if hidden is not None and hidden.pre.size:
        hidden_selected_mask[hidden.pre, hidden.post] = True
    teacher_dopa_w = np.full(n_outputs, args.dopamine_weight, dtype=np.float32)
    if args.column_winners:
        p_bits *= args.column_winners / 10
    head_d_h = (-p_bits * teacher_dopa_w).astype(np.float32)
    helper_config = {
        "head_fanin": args.head_fanin,
        "teacher_dopamine_weight": 0.0,
        "teacher_excitatory_weight": args.teacher_force_weight,
        "head_threshold": 1,
        "head_leak": 0,
        "memory_negative_activation_threshold": int(
            memory_meta.get("negative_activation_threshold", 32767)
        ),
        "d_h": 0.0,
        "w_min": args.w_min,
        "w_max": args.w_max,
        "dopamine_plasticity_period": 10,
        "dopamine_plasticity_time": 10,
        "output_delay_ticks": output_delay,
        "skip_delay": output_delay,
        "teacher_dopamine_delay": output_delay,
        "teacher_excitatory_delay": output_delay,
        "hidden_delay": 1,
        "hidden_trainable": 1 if (hidden is not None and args.hidden_trainable) else 0,
        "hidden_teacher_dopamine_delay": 2,
        "hidden_teacher_excitatory_delay": 2,
        "hidden_teacher_force_weight": (
            float(args.teacher_force_weight)
            if (hidden is not None and args.hidden_trainable)
            else 0.0
        ),
        "hidden_teacher_dopamine_weight": float(
            args.dopamine_weight
            if args.hidden_dopamine_weight is None
            else args.hidden_dopamine_weight
        ),
        "write_memory_spikes": 1,
    }
    write_workdir(
        workdir,
        backend_path=backend,
        encoder=encoder,
        memory=memory,
        n_outputs=n_outputs,
        initial_weights=initial_weights,
        config=helper_config,
        head_d_h=head_d_h,
        teacher_dopa_w=teacher_dopa_w,
        skip_pre=skip_pre,
        skip_post=skip_post,
        skip_w=skip_init_weights,
        hidden=hidden,
        hidden_d_h=hidden_d_h,
        hidden_dopa_w=hidden_dopa_w,
    )
    # Save static arrays outside temp format for the required artifact list.
    np.savez_compressed(
        root / "knp_initial_weights.npz",
        weights=initial_weights,
        head_mask=head_mask,
        pre=memory.pre,
        post=memory.post,
        head_d_h=head_d_h,
        teacher_dopamine_weight=teacher_dopa_w,
        memory_thresholds=memory.thresholds,
        memory_leaks=memory.leaks,
        skip_pre=skip_pre,
        skip_post=skip_post,
        skip_weights=skip_init_weights,
        hidden_n_neurons=np.array(hidden.n_hidden if hidden is not None else 0, dtype=np.int32),
        hidden_thresholds=(hidden.thresholds if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_leaks=(hidden.leaks if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_pre=(hidden.pre if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_post=(hidden.post if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_weight=(hidden.weight if hidden is not None else np.zeros(0, dtype=np.float32)),
        hidden_weights=hidden_init_weights,
        hidden_d_h=(hidden_d_h if hidden_d_h is not None else np.zeros(0, dtype=np.float32)),
        hidden_dopamine_weight=(
            hidden_dopa_w if hidden_dopa_w is not None else np.zeros(0, dtype=np.float32)
        ),
    )
    _json_write(
        root / "teacher_config.json",
        {
            "mechanism": "KNP teacher input lines -> DOPAMINE/EXCITATORY delta projections -> plastic head",
            "label_api": (
                "KNP 2.0 has no separate supervised API; verified teacher-dopamine "
                "delta projection mechanism is used."
            ),
            "teacher_length_ticks": 1,
            "teacher_active_only_in_training": True,
            "dopamine_delay_ticks": output_delay,
            "dopamine_weight_per_output": teacher_dopa_w.tolist(),
            "excitatory_force_delay_ticks": output_delay,
            "excitatory_force_weight": float(args.teacher_force_weight),
            "excitatory_projection_type": "SynapticResourceSTDPDeltaSynapse with fixed narrow w_min/w_max band (non-forcing current)",
            "excitatory_force_applied_to_all_bits_during_training": bool(
                args.teacher_force_weight != 0.0
            ),
            "dopamine_lines_reward_only_positive_teacher_bits": True,
            "per_output_hebbian_d_h": head_d_h.tolist(),
            "teacher_line_offset_scheme": (
                "Single input channel to avoid KNP 2.0 ModelLoader unordered-bucket channel collision (issue #146): "
                "input lines [0, n_inputs); teacher DOPAMINE lines [n_inputs, n_inputs+n_outputs); "
                "teacher force lines [n_inputs+n_outputs, n_inputs+2*n_outputs)."
            ),
            "teacher_disabled_at_eval": True,
        },
    )

    weights_path_in = workdir / "current_weights.f32"
    weights_path_in.write_bytes(initial_weights.tobytes())
    Path(str(weights_path_in) + ".skip.f32").write_bytes(skip_init_weights.tobytes())
    Path(str(weights_path_in) + ".hidden.f32").write_bytes(hidden_init_weights.tobytes())

    weight_history: dict[str, np.ndarray] = {
        "initial": initial_weights.copy(),
        "skip_initial": skip_init_weights.copy(),
        "hidden_initial": hidden_init_weights.copy(),
    }
    hidden_weight_history: dict[str, np.ndarray] = {"initial": hidden_init_weights.copy()}
    hidden_log_lines: list[str] = []
    threshold_history: dict[str, np.ndarray] = {}
    epoch_records: list[dict[str, Any]] = []
    log_lines: list[str] = []
    previous_weights = initial_weights.copy()
    previous_skip_weights = skip_init_weights.copy()
    selected_epoch = 0
    selected_score = -1.0
    selected_weights = initial_weights.copy()
    selected_skip_weights = skip_init_weights.copy()
    selected_thresholds = np.ones(n_outputs, dtype=np.int32)
    selected_train_metrics: dict[str, Any] = {}
    total_start = time.perf_counter()
    selected_hidden_weights = hidden_init_weights.copy()

    if hidden is not None and args.hidden_trainable:
        previous_hidden = hidden_init_weights.copy()
        for hidden_epoch in range(1, args.hidden_epochs + 1):
            hidden_start = time.perf_counter()
            hidden_weights_out = workdir / f"hidden_stage_weights_{hidden_epoch:02d}.f32"
            hidden_spikes_path = workdir / f"hidden_stage_train_{hidden_epoch:02d}.u8"
            run_helper(
                [
                    "train-epoch",
                    workdir,
                    weights_path_in,
                    workdir / "fit_events.txt",
                    hidden_weights_out,
                    hidden_spikes_path,
                    "1",
                    "1",
                    "hidden",
                ]
            )
            head_after_hidden = np.fromfile(hidden_weights_out, dtype=np.float32).reshape(
                plastic_pre_count, n_outputs
            )
            skip_after_hidden = np.fromfile(
                str(hidden_weights_out) + ".skip.f32", dtype=np.float32
            ).reshape(encoder.n_inputs, n_outputs)
            hidden_weights_epoch = np.fromfile(
                str(hidden_weights_out) + ".hidden.f32", dtype=np.float32
            ).reshape(memory.n_memory, hidden.n_hidden)
            changed_hidden = int(
                np.count_nonzero(
                    hidden_selected_mask
                    & (np.abs(hidden_weights_epoch - previous_hidden) > 1e-7)
                )
            )
            hidden_elapsed = time.perf_counter() - hidden_start
            hidden_weight_history[f"epoch_{hidden_epoch:02d}"] = hidden_weights_epoch.copy()
            hidden_record = {
                "phase": "hidden",
                "epoch": hidden_epoch,
                "changed_hidden_synapses": changed_hidden,
                "hidden_weight_stats_before": weight_statistics(previous_hidden),
                "hidden_weight_stats_after": weight_statistics(hidden_weights_epoch),
                "head_weight_max_abs_change": float(
                    np.max(np.abs(head_after_hidden - initial_weights))
                ),
                "epoch_seconds": hidden_elapsed,
            }
            hidden_log_lines.append(json.dumps(hidden_record, ensure_ascii=False))
            print(
                f"hidden epoch {hidden_epoch:02d}: changed={changed_hidden} "
                f"hidden_mean={hidden_weights_epoch.mean():.5f} "
                f"head_max_change={hidden_record['head_weight_max_abs_change']:.2e} "
                f"seconds={hidden_elapsed:.2f}"
            )
            previous_hidden = hidden_weights_epoch.copy()
            weights_path_in.write_bytes(head_after_hidden.tobytes())
            Path(str(weights_path_in) + ".skip.f32").write_bytes(skip_after_hidden.tobytes())
            Path(str(weights_path_in) + ".hidden.f32").write_bytes(hidden_weights_epoch.tobytes())
        selected_hidden_weights = previous_hidden.copy()
        np.savez_compressed(root / "hidden_weight_history.npz", **hidden_weight_history)
        (root / "hidden_training_log.jsonl").write_text(
            "\n".join(hidden_log_lines) + "\n", encoding="utf-8"
        )

    # The memory is frozen. Reuse its teacher-off KNP response to route
    # dopamine using the head weights at the beginning of each epoch.
    fit_path = workdir / "fit_events.txt"
    if args.column_winners == 2:
        probe = workdir / "fit_probe.u8"
        run_helper(["eval", workdir, weights_path_in, fit_path, probe])
        fit_memory = _read_mem_spikes(Path(str(probe) + ".mem.u8"), len(fit_bits), plastic_pre_count)
        fit_path = workdir / "competitive_events.txt"
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        if args.column_winners == 2:
            rewards = column_rewards(fit_memory, previous_weights, transformed["fit"][1],
                                     args.column_winners, [args.seed, epoch])
            write_events(fit_path, segments["fit"]["input_spikes"], rewards)
            np.savez_compressed(root / f"rewards_{epoch:02d}.npz", rewards=rewards)
        weights_out = workdir / f"weights_epoch_{epoch:02d}.f32"
        train_spikes_path = workdir / f"train_epoch_{epoch:02d}.u8"
        run_helper(
            [
                "train-epoch",
                workdir,
                weights_path_in,
                fit_path,
                weights_out,
                train_spikes_path,
                "1",
                "1",
                "head",
            ]
        )
        weights_epoch = np.fromfile(weights_out, dtype=np.float32).reshape(
            plastic_pre_count, n_outputs
        )
        skip_epoch = np.fromfile(
            str(weights_out) + ".skip.f32", dtype=np.float32
        ).reshape(encoder.n_inputs, n_outputs)
        if hidden is not None and args.hidden_trainable:
            hidden_epoch_snapshot = np.fromfile(
                str(weights_out) + ".hidden.f32", dtype=np.float32
            ).reshape(memory.n_memory, hidden.n_hidden)
        else:
            hidden_epoch_snapshot = selected_hidden_weights
        if np.any(weights_epoch[~head_mask]):
            raise RuntimeError("inactive head weights changed; rebuild the native KNP runner")
        weight_history[f"epoch_{epoch:02d}"] = weights_epoch.copy()
        weight_history[f"skip_epoch_{epoch:02d}"] = skip_epoch.copy()
        changed_memory = count_changed_synapses(previous_weights, weights_epoch)
        changed_skip = int(
            np.count_nonzero(
                skip_selected_mask
                & (np.abs(skip_epoch - previous_skip_weights) > 1e-7)
            )
        )
        changed_this_epoch = changed_memory + changed_skip

        cal_spikes_path = workdir / f"cal_epoch_{epoch:02d}.u8"
        run_helper(
            [
                "eval",
                workdir,
                weights_out,
                workdir / "cal_events.txt",
                cal_spikes_path,
            ]
        )
        cal_pre_spikes = _read_mem_spikes(
            Path(str(cal_spikes_path) + (".hidden.u8" if hidden is not None else ".mem.u8")),
            len(transformed["cal"][0]),
            plastic_pre_count,
        )
        cal_bits, cal_classes, _ = transformed["cal"]
        cal_potentials = cal_pre_spikes.astype(np.float64) @ weights_epoch.astype(np.float64)
        cal_potentials = cal_potentials + (
            segments["cal"]["input_spikes"].astype(np.float64)
            @ skip_epoch.astype(np.float64)
        )
        thresholds_epoch = select_thresholds(
            cal_potentials,
            cal_bits,
            n_outputs=n_outputs,
            invalid_code_penalty=args.invalid_code_penalty,
        )
        threshold_history[f"epoch_{epoch:02d}"] = thresholds_epoch.copy()
        cal_pred = predict_bits_from_potential(cal_potentials, thresholds_epoch)
        cal_metrics = compute_metrics(cal_pred, cal_bits, cal_classes)

        train_spikes = read_output_spikes(
            train_spikes_path, len(transformed["fit"][0]), n_outputs
        )
        fit_bits_for_metrics, fit_classes, _ = transformed["fit"]
        train_metrics = compute_metrics(train_spikes, fit_bits_for_metrics, fit_classes)
        train_metrics["teacher_forced_output_note"] = (
            "During Mode A training the non-forcing teacher current is active on all "
            "output bits, so training-time output spikes are not a teacher-off "
            "quality metric."
        )
        epoch_elapsed = time.perf_counter() - epoch_start
        score = cal_metrics["macro_f1"] if args.stage == 2 else cal_metrics["f1"]
        record = {
            "epoch": epoch,
            "cal_score_name": "macro_f1" if args.stage == 2 else "f1",
            "cal_score": score,
            "selected_thresholds": thresholds_epoch.tolist(),
            "cal_metrics": cal_metrics,
            "train_metrics": train_metrics,
            "changed_synapses_this_epoch": changed_this_epoch,
            "changed_memory_synapses_this_epoch": changed_memory,
            "changed_skip_synapses_this_epoch": changed_skip,
            "weight_stats_before": weight_statistics(previous_weights),
            "weight_stats_after": weight_statistics(weights_epoch),
            "epoch_seconds": epoch_elapsed,
        }
        epoch_records.append(record)
        log_lines.append(json.dumps(record, ensure_ascii=False))
        print_metrics_summary(cal_metrics, f"epoch {epoch:02d} cal")
        print(
            f"  changed={changed_this_epoch} weight_mean={weights_epoch.mean():.5f} "
            f"score={score:.4f} thresholds={thresholds_epoch.tolist()} "
            f"seconds={epoch_elapsed:.2f}"
        )
        if score > selected_score + 1e-12:
            selected_score = score
            selected_epoch = epoch
            selected_weights = weights_epoch.copy()
            selected_skip_weights = skip_epoch.copy()
            selected_thresholds = thresholds_epoch.copy()
            selected_train_metrics = train_metrics
        previous_weights = weights_epoch.copy()
        previous_skip_weights = skip_epoch.copy()
        weights_path_in.write_bytes(weights_epoch.tobytes())
        Path(str(weights_path_in) + ".skip.f32").write_bytes(skip_epoch.tobytes())
        Path(str(weights_path_in) + ".hidden.f32").write_bytes(hidden_epoch_snapshot.tobytes())

    weight_history["thresholds_initial"] = np.ones(n_outputs, dtype=np.int32)
    for key, value in threshold_history.items():
        weight_history[f"thresholds_{key}"] = value
    np.savez_compressed(root / "weight_history.npz", **weight_history)
    np.savez_compressed(
        root / "knp_final_weights.npz",
        weights=selected_weights,
        head_mask=head_mask,
        thresholds=selected_thresholds.astype(np.int32),
        selected_epoch=np.array(selected_epoch, dtype=np.int32),
        head_d_h=head_d_h,
        teacher_dopamine_weight=teacher_dopa_w,
        pre=memory.pre,
        post=memory.post,
        memory_thresholds=memory.thresholds,
        memory_leaks=memory.leaks,
        skip_pre=skip_pre,
        skip_post=skip_post,
        skip_weights=selected_skip_weights,
        hidden_n_neurons=np.array(hidden.n_hidden if hidden is not None else 0, dtype=np.int32),
        hidden_thresholds=(hidden.thresholds if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_leaks=(hidden.leaks if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_pre=(hidden.pre if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_post=(hidden.post if hidden is not None else np.zeros(0, dtype=np.int32)),
        hidden_weight=(hidden.weight if hidden is not None else np.zeros(0, dtype=np.float32)),
        hidden_weights=selected_hidden_weights,
        hidden_d_h=(hidden_d_h if hidden_d_h is not None else np.zeros(0, dtype=np.float32)),
        hidden_dopamine_weight=(
            hidden_dopa_w if hidden_dopa_w is not None else np.zeros(0, dtype=np.float32)
        ),
    )
    # Keep hidden weights in the main weight history as well.
    weight_history["hidden_final"] = selected_hidden_weights.copy()
    np.savez_compressed(root / "weight_history.npz", **weight_history)
    (root / "knp_training_log.jsonl").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )

    # Fix selected integer thresholds in the helper workdir and run final KNP evaluations.
    (workdir / "head_threshold.i32").write_bytes(selected_thresholds.astype(np.int32).tobytes())
    final_weights_path = workdir / "final_selected_weights.f32"
    final_weights_path.write_bytes(selected_weights.astype(np.float32).tobytes())
    Path(str(final_weights_path) + ".skip.f32").write_bytes(
        selected_skip_weights.astype(np.float32).tobytes()
    )
    Path(str(final_weights_path) + ".hidden.f32").write_bytes(
        selected_hidden_weights.astype(np.float32).tobytes()
    )

    final_metrics: dict[str, dict[str, Any]] = {}
    potential_stats_for_audit: dict[str, Any] = {}
    evals_seconds: dict[str, float] = {}
    for name in ("fit", "cal", "val", "test"):
        bits, classes, _ = transformed[name]
        metrics, stats, elapsed = _model_metrics_for_split(
            args.stage,
            name,
            workdir,
            final_weights_path,
            selected_weights,
            selected_thresholds,
            workdir / f"{name}_events.txt",
            bits,
            classes,
            memory_spec,
            segments[name]["input_spikes"],
            skip_weights=selected_skip_weights,
            hidden=hidden,
            hidden_spec=(hidden_spec if not (hidden is not None and args.hidden_trainable) else None),
            hidden_weights=(selected_hidden_weights if args.hidden_trainable else None),
        )
        final_metrics[name] = metrics
        potential_stats_for_audit[name] = stats
        evals_seconds[name] = elapsed
        print_metrics_summary(metrics, f"final {name} (teacher off)")
        print(
            f"  KNP-vs-reference mismatches={metrics['knp_vs_numpy_readout_mismatches']} "
            f"KNP-memory-vs-NumPy mismatches={metrics['knp_memory_vs_numpy_mismatches']} "
            f"seconds={elapsed:.2f}"
        )
        if name == "cal":
            _json_write(root / "cal_metrics.json", metrics)
        elif name == "val":
            _json_write(root / "val_metrics.json", metrics)
        elif name == "test":
            _json_write(root / "test_metrics.json", metrics)

    # Mode A train metrics for the selected epoch plus weight-change statistics.
    train_artifact = dict(selected_train_metrics)
    train_artifact.update(
        {
            "selected_epoch": selected_epoch,
            "mode": "A_train_with_teacher",
            "weight_changes": {
                "total_changed_synapses_from_initial": count_changed_synapses(
                    initial_weights, selected_weights
                )
                + int(
                    np.count_nonzero(
                        skip_selected_mask
                        & (np.abs(selected_skip_weights - skip_init_weights) > 1e-7)
                    )
                ),
                "changed_memory_synapses": count_changed_synapses(
                    initial_weights, selected_weights
                ),
                "changed_skip_synapses": int(
                    np.count_nonzero(
                        skip_selected_mask
                        & (np.abs(selected_skip_weights - skip_init_weights) > 1e-7)
                    )
                ),
                "total_synapses": int(selected_weights.size + len(skip_pre)),
                "weight_stats_initial": weight_statistics(initial_weights),
                "weight_stats_final": weight_statistics(selected_weights),
            },
        }
    )
    _json_write(root / "train_metrics.json", train_artifact)

    # Mode C reset check: same target after clean start, after another window,
    # and after an explicit reset (fresh KNP backend with the same saved weights).
    reset_count = min(192, len(transformed["cal"][0]) // 2)
    if reset_count < 1:
        raise ValueError("not enough calibration samples for reset check")
    target_x = segments["cal"]["input_spikes"][-reset_count:]
    target_bits = transformed["cal"][0][-reset_count:]
    prefix_x = segments["cal"]["input_spikes"][:reset_count]
    prefix_bits = transformed["cal"][0][:reset_count]
    target_events = workdir / "reset_target_events.txt"
    prefix_events = workdir / "reset_prefix_events.txt"
    write_events(target_events, target_x, np.repeat(target_bits, args.population_size, axis=1))
    write_events(prefix_events, prefix_x, np.repeat(prefix_bits, args.population_size, axis=1))
    a_path = workdir / "reset_clean.u8"
    b_path = workdir / "reset_after_prefix.u8"
    c_path = workdir / "reset_after_explicit.u8"
    b_prefix_path = workdir / "reset_after_prefix_prefix.u8"
    c_prefix_path = workdir / "reset_after_explicit_prefix.u8"
    run_helper(["eval", workdir, final_weights_path, target_events, a_path])
    run_helper(
        [
            "eval",
            workdir,
            final_weights_path,
            target_events,
            b_path,
            prefix_events,
            b_prefix_path,
            "0",
        ]
    )
    run_helper(
        [
            "eval",
            workdir,
            final_weights_path,
            target_events,
            c_path,
            prefix_events,
            c_prefix_path,
            "1",
        ]
    )
    spikes_a = read_output_spikes(a_path, reset_count, n_outputs)
    spikes_b = read_output_spikes(b_path, reset_count, n_outputs)
    spikes_c = read_output_spikes(c_path, reset_count, n_outputs)
    mem_a = _read_mem_spikes(Path(str(a_path) + ".mem.u8"), reset_count, memory.n_memory)
    mem_c = _read_mem_spikes(Path(str(c_path) + ".mem.u8"), reset_count, memory.n_memory)
    reset_report = {
        "window_samples": int(reset_count),
        "clean_start_matches_explicit_reset_output_bits": bool(np.array_equal(spikes_a, spikes_c)),
        "clean_start_matches_explicit_reset_memory_spikes": bool(np.array_equal(mem_a, mem_c)),
        "output_bit_mismatches_clean_vs_reset": int(np.count_nonzero(spikes_a != spikes_c)),
        "memory_spike_mismatches_clean_vs_reset": int(np.count_nonzero(mem_a != mem_c)),
        "output_bit_mismatches_clean_vs_after_prefix": int(np.count_nonzero(spikes_a != spikes_b)),
        "passed": bool(np.array_equal(spikes_a, spikes_c) and np.array_equal(mem_a, mem_c)),
        "note": (
            "Explicit reset is implemented by rebuilding the KNP backend/network "
            "with the same saved weights before the target segment; this resets "
            "carry-memory state and matches a clean start."
        ),
    }
    _json_write(root / "reset_check.json", reset_report)

    audit = hardware_audit(
        memory,
        selected_weights,
        selected_thresholds,
        encoder,
        potential_stats_for_audit["test"],
        skip_pre=skip_pre,
        skip_post=skip_post,
        skip_weights=selected_skip_weights,
        hidden=hidden,
        head_mask=head_mask,
        hidden_weights_matrix=(
            selected_hidden_weights
            if (hidden is not None and args.hidden_trainable)
            else None
        ),
    )
    _json_write(root / "hardware_audit.json", audit)

    total_elapsed = time.perf_counter() - total_start
    verification = {
        "knp_version": KNP_VERSION,
        "selected_epoch": selected_epoch,
        "thresholds": selected_thresholds.tolist(),
        "knp_cpu_vs_numpy_reference_readout": {
            name: {
                "mismatched_bits": final_metrics[name]["knp_vs_numpy_readout_mismatches"],
                "samples": final_metrics[name]["n_samples"],
            }
            for name in ("cal", "val", "test")
        },
        "knp_memory_vs_numpy_altailif_reference": {
            name: {
                "mismatched_spikes": final_metrics[name]["knp_memory_vs_numpy_mismatches"],
                "samples": final_metrics[name]["n_samples"],
            }
            for name in ("cal", "val", "test")
        },
        **(
            {
                "knp_hidden_vs_numpy_altailif_reference": {
                    name: {
                        "mismatched_spikes": final_metrics[name]["knp_hidden_vs_numpy_mismatches"],
                        "samples": final_metrics[name]["n_samples"],
                    }
                    for name in ("cal", "val", "test")
                }
            }
            if hidden is not None and hidden_spec is not None
            else {}
        ),
        "latency": {
            "ticks_per_forecast": 1,
            "output_latency_ticks": helper_config["output_delay_ticks"],
            "eval_seconds": evals_seconds,
            "us_per_sample": {
                name: 1e6 * evals_seconds[name] / max(len(transformed[name][0]), 1)
                for name in ("cal", "val", "test")
            },
            "measurement_note": "wall time of one helper eval process including KNP load/output write",
        },
        "reset_check_passed": reset_report["passed"],
        "hardware_audit_passed": audit["passed"],
        "altai_spec_exported": audit["altai_spec_exported"],
        "exported_graph_equivalence": (
            "No AltAI spec was emitted by training. CPU KNP and NumPy memory and "
            + ("hidden references and " if hidden is not None else "")
            + "head readout agree on the evaluated splits."
        ),
        "physical_altai_validation": {
            "performed": False,
            "status": "not_performed",
            "reason": (
                "No physical AltAI-2 processor or AltAI emulator backend is present "
                "in this workspace; only the KNP CPU backend was available."
            ),
        },
    }
    _json_write(root / "verification.json", verification)

    # Stage 3 decision: fixed memory is sufficient for this first prototype if
    # teacher-off quality beats the zero baseline; otherwise memory plasticity
    # would be activated in the recommended staged order.
    if args.stage == 2:
        quality = {
            name: {
                "macro_f1": final_metrics[name]["macro_f1"],
                "zero_baseline_macro_f1": final_metrics[name]["zero_baseline"]["macro_f1"],
                "class_accuracy": final_metrics[name]["class_accuracy"],
                "zero_baseline_class_accuracy": final_metrics[name]["zero_baseline"]["class_accuracy"],
                "class_f1_3": final_metrics[name]["class_f1_3"],
                "class_f1_4": final_metrics[name]["class_f1_4"],
            }
            for name in ("cal", "val", "test")
        }
        above_baseline = all(
            quality[name]["macro_f1"] > quality[name]["zero_baseline_macro_f1"]
            for name in ("cal", "val", "test")
        )
        primary_metric = "macro_f1"
    else:
        quality = {
            name: {
                "f1": final_metrics[name]["f1"],
                "zero_baseline_f1": final_metrics[name]["zero_baseline"]["f1"],
                "accuracy": final_metrics[name]["accuracy"],
                "zero_baseline_accuracy": final_metrics[name]["zero_baseline"]["accuracy"],
            }
            for name in ("cal", "val", "test")
        }
        above_baseline = all(
            quality[name]["f1"] > quality[name]["zero_baseline_f1"]
            for name in ("cal", "val", "test")
        )
        primary_metric = "f1"
    stage3_assessment = {
        "fixed_memory_used": True,
        "memory_neurons": int(memory.n_memory),
        "memory_synapses": int(memory.pre.size),
        "primary_metric": primary_metric,
        "fixed_memory_quality": quality,
        "quality_above_zero_baseline_on_cal_val_test": bool(above_baseline),
        "memory_plasticity_activated": False,
        "hidden_layer_trainable": bool(hidden is not None and args.hidden_trainable),
        "decision": (
            "Fixed memory was retained for v1 because teacher-off quality is above "
            "the zero baseline on cal, val and test. Stage 3 memory plasticity was "
            "therefore assessed but not activated; if target quality requires it, "
            "freeze the head, train input->memory first, then alternate head/memory."
            if above_baseline
            else "Fixed memory did not clear the zero-baseline acceptance check; "
            "stage 3 memory plasticity should be activated next."
        ),
        "recommended_order_if_needed": [
            "freeze class_head and make input->memory plastic",
            "alternate memory and head plasticity",
            "only then try joint updates",
        ],
    }
    _json_write(root / "stage3_memory_assessment.json", stage3_assessment)

    run_metadata = {
        "stage": args.stage,
        "task": target_definition["stage_task"],
        "seed": args.seed,
        "knp_version": KNP_VERSION,
        "backend": {
            "path": str(backend),
            "kind": "SingleThreadedCPUBackend",
            "plasticity_supported": True,
        },
        "runner": {"path": str(runner), "source": "packages/knp_forecast/native/knp_native_runner.cpp"},
        "encoder": {
            "kind": "TelemetryEncoder Revised Carry (deduplicated sensitive deltas)",
            "n_inputs": encoder.n_inputs,
            "fitted_rows": [encoder_rows.start, encoder_rows.stop],
            "delta_quantiles": [0.1, 0.5, 0.8, 0.95],
        },
        "split_rows": {name: [rows.start, rows.stop] for name, rows in split_rows.items()},
        "class_thresholds_c": list(definition.thresholds_c),
        "n_classes": 2 if args.stage == 1 else 5,
        "output_bits": n_outputs,
        "population_size": args.population_size,
        "head_fanin": args.head_fanin or plastic_pre_count,
        "logical_bits": 5 if args.column_winners else (4 if args.stage == 2 else 1),
        "column_winners": args.column_winners,
        "decoder": (
            "column_argmax" if args.column_winners
            else "highest_active_strict_majority" if args.stage == 2 else "binary"
        ),
        "initial_jitter": 0.05 if args.population_size > 1 else 0.0,
        "memory": {
            "n_neurons": memory.n_memory,
            "n_synapses": int(memory.pre.size),
            "fixed": True,
            "source": memory_meta["source"],
            "topology": memory_meta["note"],
            "spec": memory_meta,
        },
        "hidden": {
            **hidden_meta,
            "changed_hidden_synapses": int(
                np.count_nonzero(
                    hidden_selected_mask
                    & (np.abs(selected_hidden_weights - hidden_init_weights) > 1e-7)
                )
            )
            if hidden is not None
            else 0,
        },
        "stdp": {
            "plastic_projection": (
                ("hidden" if hidden is not None else "memory")
                + " -> class_head SynapticResourceSTDPDeltaSynapse"
                + (
                    " + direct input -> class_head SynapticResourceSTDPDeltaSynapse"
                    if len(skip_pre)
                    else ""
                )
            ),
            "w_min": args.w_min,
            "w_max": args.w_max,
            "dopamine_plasticity_period": 10,
            "dopamine_plasticity_time": 10,
            "d_h_per_output": head_d_h.tolist(),
            "teacher_dopamine_weight_per_output": teacher_dopa_w.tolist(),
            "teacher_force_weight": args.teacher_force_weight,
            "d_u": 0.0,
            "stability_change_parameter": 0.0,
            "plasticity_enabled_during_training": True,
            "plasticity_disabled_during_eval": True,
        },
        "teacher": {
            "length_ticks": 1,
            "enabled_during_training": True,
            "disabled_during_eval": True,
            "mechanism": "DOPAMINE reward lines + non-forcing excitatory teacher current",
        },
        "direct_skip": skip_selection_meta,
        "threshold_selection": {
            "selected_on": "cal",
            "integer_thresholds": True,
            "objective": "cal macro-F1" if args.column_winners else "cal macro-F1 minus invalid_code_penalty * invalid_code_share",
            "invalid_code_penalty": float(args.invalid_code_penalty),
            "note": "one threshold per class" if args.column_winners else "applies to four-bit ordinal output; stage 1 uses binary F1",
        },
        "epochs": args.epochs,
        "selected_epoch": selected_epoch,
        "selected_thresholds": selected_thresholds.tolist(),
        "selected_cal_score": selected_score,
        "changed_synapses": count_changed_synapses(initial_weights, selected_weights)
        + int(
            np.count_nonzero(
                skip_selected_mask
                & (np.abs(selected_skip_weights - skip_init_weights) > 1e-7)
            )
        ),
        "changed_memory_synapses": count_changed_synapses(initial_weights, selected_weights),
        "changed_skip_synapses": int(
            np.count_nonzero(
                skip_selected_mask
                & (np.abs(selected_skip_weights - skip_init_weights) > 1e-7)
            )
        ),
        "total_plastic_synapses": int(head_mask.sum() + len(skip_pre)),
        "reset_rules": {
            "encoder_reset": "at start of each chronological segment",
            "memory_state": "carry within a continuous segment; reset at segment/device boundaries",
            "epoch_boundary": "fresh backend/network instance per epoch",
            "explicit_reset": "rebuild backend/network from saved weights (verified in reset_check.json)",
        },
        "hardware_audit": {
            "passed": audit["passed"],
            "status": audit["status"],
            "altai_spec_exported": audit["altai_spec_exported"],
            "report": "hardware_audit.json",
        },
        "physical_altai_validation": "not_performed",
        "no_numpy_or_torch_weight_updates": True,
        "total_seconds": total_elapsed,
        "artifacts": {
            "initial_weights": "knp_initial_weights.npz",
            "final_weights": "knp_final_weights.npz",
            "weight_history": "weight_history.npz",
            "training_log": "knp_training_log.jsonl",
            "metrics": ["train_metrics.json", "cal_metrics.json", "val_metrics.json", "test_metrics.json"],
            "verification": "verification.json",
            "reset_check": "reset_check.json",
            "hardware_audit": "hardware_audit.json",
            "stage3_memory_assessment": "stage3_memory_assessment.json",
            "memory_source": "memory_source.json",
            "direct_skip": "direct_skip.json",
            "hidden_source": "hidden_source.json",
            "hidden_weight_history": (
                "hidden_weight_history.npz"
                if hidden is not None and args.hidden_trainable
                else None
            ),
            "hidden_training_log": (
                "hidden_training_log.jsonl"
                if hidden is not None and args.hidden_trainable
                else None
            ),
        },
    }
    _json_write(root / "run.json", run_metadata)
    print(f"artifacts: {root}")
    print(f"selected epoch {selected_epoch}, cal score {selected_score:.4f}, hardware audit passed={audit['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
