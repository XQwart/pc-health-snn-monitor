"""Post-training quantization and AltAI-2 export of a native KNP classifier run.

The KNP CPU training loop produces floating-point plastic head weights.  This
script quantizes the trained head to AltAI-2 constraints (integer weights,
<=4 unique nonzero magnitudes per postsynaptic neuron, fan-in <=512), recalibrates
integer activation thresholds on cal, exports ``altai_spec.npz`` and verifies
KNP CPU / NumPy / quantized readout equivalence.  It does not modify KNP weights
during training; it is the separate hardware calibration path from plan §9.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import altai_hardware as ah
from native_classifier import (
    KNP_VERSION,
    compute_metrics,
    select_column_thresholds,
    decode_ordinal,
    ordinal_votes,
    predict_bits_from_potential,
    runtime_env,
    weight_statistics,
)


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _quantize_column(column: np.ndarray, target_max: int, max_unique: int) -> tuple[np.ndarray, dict[str, Any]]:
    column = np.asarray(column, dtype=np.float64)
    abs_max = float(np.max(np.abs(column))) if column.size else 0.0
    if abs_max <= 0.0:
        return np.ones(column.shape, dtype=np.int32), {
            "scale_to_max": 1.0,
            "centers": [1],
            "raw_scaled_max": 0.0,
        }
    scale = float(target_max) / abs_max
    scaled = np.abs(column) * scale
    quantiles = np.linspace(0.1, 0.9, max_unique)
    centers = np.unique(
        np.clip(np.round(np.quantile(scaled, quantiles)), 1, target_max)
    ).astype(np.int64)
    if centers.size == 0:
        centers = np.array([1], dtype=np.int64)
    for _ in range(40):
        distances = np.abs(scaled[:, None] - centers[None, :])
        assignment = np.argmin(distances, axis=1)
        updated = []
        for k in range(len(centers)):
            values = scaled[assignment == k]
            if values.size:
                updated.append(int(np.clip(round(float(values.mean())), 1, target_max)))
        new_centers = np.unique(np.asarray(updated, dtype=np.int64))
        if new_centers.size == 0:
            new_centers = np.array([1], dtype=np.int64)
        if np.array_equal(new_centers, centers):
            break
        centers = new_centers
    assignment = np.argmin(np.abs(scaled[:, None] - centers[None, :]), axis=1)
    magnitudes = centers[assignment].astype(np.int32)
    signs = np.where(column < 0.0, -1, 1).astype(np.int32)
    quantized = signs * magnitudes
    return quantized, {
        "scale_to_max": float(scale),
        "centers": centers.tolist(),
        "quantized_unique_abs": [int(v) for v in np.unique(np.abs(quantized)).tolist()],
        "raw_scaled_max": float(scaled.max()),
        "quantization_mae": float(np.mean(np.abs(column - quantized / scale))),
    }


def quantize_head_weights(
    weights: np.ndarray, target_max: int = 96, max_unique: int = 4,
    *, head_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 2:
        raise ValueError("weights must be a 2-D matrix")
    if not (1 <= target_max <= ah.ALTAI_MAX_WEIGHT_MAG):
        raise ValueError("target_max must fit AltAI 8-bit magnitude")
    if head_mask is None:
        head_mask = np.ones_like(weights, dtype=bool)
    if head_mask.shape != weights.shape or head_mask.dtype != np.bool_ or not head_mask.any(axis=0).all():
        raise ValueError("expected a boolean head mask with inputs for every neuron")
    if np.any(weights[~head_mask]):
        raise ValueError("nonzero weight outside head mask")
    quantized = np.zeros(weights.shape, dtype=np.int32)
    columns = []
    for j in range(weights.shape[1]):
        active = head_mask[:, j]
        q, meta = _quantize_column(weights[active, j], target_max, max_unique)
        quantized[active, j] = q
        columns.append(meta)
    return quantized, {
        "target_max_abs_weight": int(target_max),
        "max_unique_weights_per_neuron": int(max_unique),
        "columns": columns,
        "float_weight_stats": weight_statistics(weights),
        "quantized_weight_stats": weight_statistics(quantized.astype(np.float64)),
    }


def _binary_f1(pred: np.ndarray, target: np.ndarray) -> float:
    tp = int(((pred == 1) & (target == 1)).sum())
    fp = int(((pred == 1) & (target == 0)).sum())
    fn = int(((pred == 0) & (target == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _macro_f1(pred_bits: np.ndarray, target_bits: np.ndarray) -> float:
    pred_cls = decode_ordinal(pred_bits)
    target_cls = target_bits.sum(axis=1)
    values = []
    for c in range(5):
        tp = int(((pred_cls == c) & (target_cls == c)).sum())
        fp = int(((pred_cls == c) & (target_cls != c)).sum())
        fn = int(((pred_cls != c) & (target_cls == c)).sum())
        values.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(values))


def _invalid_share(pred_bits: np.ndarray) -> float:
    valid = np.all(pred_bits[:, :-1] >= pred_bits[:, 1:], axis=1)
    return float(np.mean(~valid))


def select_quantized_thresholds(
    potentials: np.ndarray,
    target_bits: np.ndarray,
    *,
    invalid_penalty: float = 1.0,
) -> np.ndarray:
    """Integer threshold selection optimized on the discrete potential values."""
    potentials = np.asarray(potentials, dtype=np.float64)
    target_bits = np.asarray(target_bits, dtype=np.int64)
    if potentials.shape[1] == 50:
        return select_column_thresholds(potentials, target_bits, multistart=True)
    if potentials.shape[1] == 32:
        if target_bits.shape != (len(potentials), 4):
            raise ValueError("expected four logical target bits")
        logical = select_quantized_thresholds(ordinal_votes(potentials), target_bits,
                                              invalid_penalty=invalid_penalty)
        return np.repeat(logical, 8)
    n_outputs = target_bits.shape[1]
    candidates: list[np.ndarray] = []
    for j in range(n_outputs):
        vals = np.unique(np.ceil(potentials[:, j]).astype(np.int64))
        cand = set([1])
        for v in vals.tolist():
            if v >= 1:
                cand.add(v)
            if v + 1 >= 1:
                cand.add(v + 1)
        candidates.append(np.asarray(sorted(cand), dtype=np.int64))

    thresholds = np.ones(n_outputs, dtype=np.int64)
    for j in range(n_outputs):
        best_f1 = -1.0
        best_t = 1
        for t in candidates[j]:
            pred = (potentials[:, j] >= t).astype(np.int64)
            f1 = _binary_f1(pred, target_bits[:, j])
            if f1 > best_f1:
                best_f1 = f1
                best_t = int(t)
        thresholds[j] = best_t

    if n_outputs in (4, 32):
        def score(ths: np.ndarray) -> float:
            pred = predict_bits_from_potential(potentials, ths)
            return _macro_f1(pred, target_bits) - invalid_penalty * _invalid_share(pred)

        current = score(thresholds)
        for _ in range(5):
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


def _load_memory_weight(run_dir: Path, n_memory: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    workdir = run_dir / "knp_workdir"
    pre = np.fromfile(workdir / "i2m_pre.i32", dtype=np.int32)
    post = np.fromfile(workdir / "i2m_post.i32", dtype=np.int32)
    weight = np.fromfile(workdir / "i2m_weight.f32", dtype=np.float32)
    if weight.size != pre.size or pre.size != post.size:
        raise ValueError("input->memory projection arrays have different sizes")
    weight_int = np.rint(weight).astype(np.int32)
    if not np.allclose(weight, weight_int):
        raise ValueError("memory input->memory weights are not integer")
    if np.any(weight_int == 0):
        raise ValueError("memory input->memory projection contains zero weights")
    return pre, post, weight_int


def _build_export_spec(
    run_dir: Path,
    run: dict[str, Any],
    quantized_head: np.ndarray,
    head_thresholds: np.ndarray,
) -> ah.AltAINetworkSpec:
    final = np.load(run_dir / "knp_final_weights.npz", allow_pickle=False)
    memory_thresholds = np.asarray(final["memory_thresholds"], dtype=np.int32)
    memory_leaks = np.asarray(final["memory_leaks"], dtype=np.int32)
    n_memory = len(memory_thresholds)
    n_outputs = quantized_head.shape[1]
    pre_i2m, post_i2m, weight_i2m = _load_memory_weight(run_dir, n_memory)
    memory_meta = dict(run.get("memory", {}).get("spec", {}))
    memory_pop = ah.AltAIPopulationSpec(
        name="memory",
        n_neurons=n_memory,
        activation_threshold=memory_thresholds,
        potential_leak=memory_leaks,
        potential_reset_value=int(memory_meta.get("potential_reset_value", 0)),
        negative_activation_threshold=int(
            memory_meta.get("negative_activation_threshold", 32767)
        ),
        is_diff=bool(memory_meta.get("is_diff", False)),
        is_reset=bool(memory_meta.get("is_reset", True)),
        leak_rev=bool(memory_meta.get("leak_rev", True)),
        saturate=bool(memory_meta.get("saturate", True)),
        do_not_save=bool(memory_meta.get("do_not_save", False)),
    )
    head_pop = ah.AltAIPopulationSpec(
        name="class_head",
        n_neurons=n_outputs,
        activation_threshold=np.asarray(head_thresholds, dtype=np.int32),
        potential_leak=np.zeros(n_outputs, dtype=np.int32),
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
        pre=pre_i2m,
        post=post_i2m,
        weight=weight_i2m,
        delay=1,
    )
    # Only connected synapses have nonzero quantized magnitudes.
    pre_head, post_head = np.nonzero(quantized_head)
    pre_head, post_head = pre_head.astype(np.int32), post_head.astype(np.int32)
    head_proj = ah.AltAIProjectionSpec(
        name="memory_to_class_head",
        src_pop="memory",
        dst_pop="class_head",
        pre=pre_head,
        post=post_head,
        weight=quantized_head[pre_head, post_head].astype(np.int32),
        delay=1,
    )
    return ah.AltAINetworkSpec(
        n_inputs=int(run["encoder"]["n_inputs"]),
        populations=[memory_pop, head_pop],
        projections=[i2m, head_proj],
        output_pop="class_head",
        output_delay_ticks=2,
        ticks_per_sample=1,
    )


def _run_verifier(
    verifier: Path,
    *,
    spec_path: Path,
    events_path: Path,
    output_path: Path,
    mode: str,
    backend_path: Path,
    meta_path: Path | None = None,
) -> None:
    pythonpath = str(Path(__file__).resolve().parent)
    env = runtime_env({"PYTHONPATH": pythonpath})
    cmd = [
        sys.executable,
        str(verifier),
        "--spec",
        str(spec_path),
        "--input",
        str(events_path),
        "--output",
        str(output_path),
        "--mode",
        mode,
    ]
    if mode == "knp":
        cmd += ["--backend", str(backend_path)]
    if meta_path is not None:
        cmd += ["--meta", str(meta_path)]
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)


def _audit_checks(
    spec: ah.AltAINetworkSpec,
    audit: dict[str, Any],
    potential_stats: dict[str, Any],
) -> tuple[dict[str, bool], bool]:
    nonzero_ok = all(bool(np.all(pr.weight != 0)) for pr in spec.projections)
    fanin_ok = all(
        int(pop["max_fanin_per_neuron"]) <= ah.ALTAI_INPUTS_PER_CORE
        for pop in audit.get("populations", {}).values()
    )
    threshold_ok = all(
        bool(np.all(p.activation_threshold >= 1))
        and bool(np.all(p.activation_threshold <= 65535))
        for p in spec.populations
    )
    checks = {
        "weights_nonzero": nonzero_ok,
        "weights_within_8bit": bool(audit["within_8bit_weights"]),
        "within_4_unique_weights_per_neuron": bool(audit["within_4_unique_weights"]),
        "bias_within_range": int(audit["bias_out_of_range_neurons"]) == 0,
        "fan_in_within_512": bool(fanin_ok),
        "activation_threshold_uint16": bool(threshold_ok),
        "potentials_within_int16": bool(potential_stats.get("within_16bit_potential", False)),
        "fits_prototype_16_cores": bool(audit["fits_prototype_16_cores"]),
        "fits_full_256_cores": bool(audit["fits_full_256_cores"]),
    }
    return checks, all(checks.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="native classifier run directory")
    parser.add_argument("--target-max-weight", type=int, default=96)
    parser.add_argument("--max-unique-weights", type=int, default=4)
    parser.add_argument("--invalid-code-penalty", type=float, default=1.0)
    parser.add_argument("--backend-path", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if bool(run.get("hidden", {}).get("enabled")):
        raise NotImplementedError("quantized export currently supports models without hidden layer")
    if bool(run.get("direct_skip", {}).get("enabled")):
        raise NotImplementedError("quantized export currently supports models without direct skip branch")
    if run.get("selected_epoch") is None:
        raise ValueError("run.json has no selected_epoch")


    final = np.load(run_dir / "knp_final_weights.npz", allow_pickle=False)
    weights = np.asarray(final["weights"], dtype=np.float64)
    if weights.ndim != 2:
        raise ValueError("final weights must be 2-D")
    n_outputs = int(run["output_bits"])
    if weights.shape[1] != n_outputs:
        raise ValueError("final weights output count mismatch")
    head_mask = final["head_mask"] if "head_mask" in final else np.ones_like(weights, dtype=bool)
    if not np.all(head_mask.sum(axis=0) == run.get("head_fanin", len(weights))):
        raise ValueError("inconsistent head fan-in")
    quantized, quant_meta = quantize_head_weights(
        weights,
        target_max=args.target_max_weight,
        max_unique=args.max_unique_weights,
        head_mask=head_mask,
    )

    workdir = run_dir / "knp_workdir"
    events: dict[str, dict[str, np.ndarray]] = {}
    memory_spikes: dict[str, np.ndarray] = {}
    for split in ("fit", "cal", "val", "test"):
        events[split] = dict(np.load(run_dir / f"{split}_events.npz", allow_pickle=False))
        mem_path = workdir / f"{split}_final.u8.mem.u8"
        n_samples = len(events[split]["input_spikes"])
        data = np.fromfile(mem_path, dtype=np.uint8)
        memory_spikes[split] = data.reshape(n_samples, weights.shape[0])

    cal_potentials = memory_spikes["cal"].astype(np.float64) @ quantized.astype(np.float64)
    quantized_thresholds = select_quantized_thresholds(
        cal_potentials,
        np.asarray(events["cal"]["target_bits"], dtype=np.int64),
        invalid_penalty=args.invalid_code_penalty,
    )
    spec = _build_export_spec(run_dir, run, quantized, quantized_thresholds)

    backend = Path(args.backend_path) if args.backend_path else Path(run["backend"]["path"])
    if not backend.is_absolute():
        backend = Path.cwd() / backend
    verifier = Path(__file__).resolve().parent / "verify_exported_graph.py"

    with tempfile.TemporaryDirectory(prefix="knp_altai_export_") as tmp:
        tmp_path = Path(tmp)
        tmp_spec = tmp_path / "altai_spec.npz"
        ah.save_altai_spec(spec, tmp_spec)

        # NumPy reference on spec for potential audit + all split outputs.
        split_results: dict[str, dict[str, Any]] = {}
        potential_stats_for_audit: dict[str, Any] = {}
        knp_meta: dict[str, dict[str, Any]] = {}
        for split in ("fit", "cal", "val", "test"):
            events_path = run_dir / f"{split}_events.npz"
            numpy_out = tmp_path / f"{split}_numpy_out.npz"
            numpy_meta = tmp_path / f"{split}_numpy_meta.json"
            _run_verifier(
                verifier,
                spec_path=tmp_spec,
                events_path=events_path,
                output_path=numpy_out,
                mode="numpy",
                backend_path=backend,
                meta_path=numpy_meta,
            )
            numpy_bits = np.load(numpy_out)["output_spikes"].astype(np.uint8)
            potential_stats_for_audit[split] = json.loads(numpy_meta.read_text())

            knp_out = tmp_path / f"{split}_knp_out.npz"
            knp_meta_path = tmp_path / f"{split}_knp_meta.json"
            _run_verifier(
                verifier,
                spec_path=tmp_spec,
                events_path=events_path,
                output_path=knp_out,
                mode="knp",
                backend_path=backend,
                meta_path=knp_meta_path,
            )
            knp_bits = np.load(knp_out)["output_spikes"].astype(np.uint8)
            knp_meta[split] = json.loads(knp_meta_path.read_text())

            quantized_pot = memory_spikes[split].astype(np.float64) @ quantized.astype(np.float64)
            ref_bits = predict_bits_from_potential(quantized_pot, quantized_thresholds)
            target_bits = np.asarray(events[split]["target_bits"], dtype=np.int64)
            target_classes = np.asarray(events[split]["classes"], dtype=np.int64)
            metrics = compute_metrics(knp_bits, target_bits, target_classes)
            metrics["exported_knp_vs_numpy_mismatches"] = int(np.count_nonzero(knp_bits != numpy_bits))
            metrics["exported_knp_vs_quantized_readout_mismatches"] = int(
                np.count_nonzero(knp_bits != ref_bits)
            )
            metrics["knp_eval_seconds"] = float(knp_meta[split]["knp_eval_seconds"])
            metrics["knp_us_per_sample"] = float(knp_meta[split]["us_per_sample"])
            split_results[split] = {
                "metrics": metrics,
                "numpy_bits": numpy_bits,
                "knp_bits": knp_bits,
            }

        audit = ah.audit_altai_network(spec)
        checks, _ = _audit_checks(spec, audit, potential_stats_for_audit["test"])
        checks["potentials_within_int16"] = all(
            bool(stats.get("within_16bit_potential", False))
            for stats in potential_stats_for_audit.values()
        )
        hardware_passed = all(checks.values())
        numpy_parity = all(
            split_results[split]["metrics"]["exported_knp_vs_numpy_mismatches"] == 0
            for split in ("fit", "cal", "val", "test")
        )
        readout_parity = all(
            split_results[split]["metrics"]["exported_knp_vs_quantized_readout_mismatches"] == 0
            for split in ("fit", "cal", "val", "test")
        )
        passed = hardware_passed and numpy_parity and readout_parity
        audit["hardware_audit_passed"] = bool(hardware_passed)
        audit["checks"] = checks
        audit["passed"] = bool(passed)
        audit["status"] = "altai_hardware_ready" if passed else "altai_export_audit_failed"
        audit["target_max_abs_weight"] = int(args.target_max_weight)
        audit["max_unique_weights_per_neuron"] = int(args.max_unique_weights)
        audit["spec_path"] = "altai_spec.npz" if passed else None
        audit["physical_altai_validation"] = "not_performed"
        _json_write(run_dir / "altai_spec_audit.json", audit)

        if passed:
            shutil.copyfile(tmp_spec, run_dir / "altai_spec.npz")

        float_weight_stats = weight_statistics(weights)
        quantization_report = {
            "run": str(run_dir),
            "method": "post-training per-output 4-magnitude integer quantization + cal threshold recalibration",
            "target_max_abs_weight": int(args.target_max_weight),
            "max_unique_weights_per_neuron": int(args.max_unique_weights),
            "float_weights": float_weight_stats,
            "quantized_weights": quant_meta["quantized_weight_stats"],
            "per_output": quant_meta["columns"],
            "float_selected_thresholds": run.get("selected_thresholds"),
            "quantized_recalibrated_thresholds": quantized_thresholds.tolist(),
            "invalid_code_penalty": float(args.invalid_code_penalty),
            "audit_passed": bool(passed),
            "note": (
                "Quantization is calibrated on cal only; fit/cal threshold recalibration "
                "never uses val/test. This is a separate hardware-calibration path per plan §9."
            ),
        }
        _json_write(run_dir / "quantization_report.json", quantization_report)

        native_float_reference = {}
        for split in ("cal", "val", "test"):
            p = run_dir / f"{split}_metrics.json"
            if p.is_file():
                native_float_reference[split] = json.loads(p.read_text(encoding="utf-8"))
        quantized_metrics = {
            "native_float_reference": native_float_reference,
            "quantized": {split: split_results[split]["metrics"] for split in ("fit", "cal", "val", "test")},
            "quantized_thresholds": quantized_thresholds.tolist(),
            "float_thresholds": run.get("selected_thresholds"),
        }
        _json_write(run_dir / "quantized_metrics.json", quantized_metrics)

        quantized_verification = {
            "spec": "altai_spec.npz" if passed else None,
            "splits": {
                split: {
                    "exported_knp_vs_numpy_spec_mismatches": split_results[split]["metrics"][
                        "exported_knp_vs_numpy_mismatches"
                    ],
                    "exported_knp_vs_quantized_readout_mismatches": split_results[split]["metrics"][
                        "exported_knp_vs_quantized_readout_mismatches"
                    ],
                    "n_samples": len(events[split]["input_spikes"]),
                    "knp_eval_seconds": split_results[split]["metrics"]["knp_eval_seconds"],
                    "knp_us_per_sample": split_results[split]["metrics"]["knp_us_per_sample"],
                    "potential_stats": potential_stats_for_audit[split],
                }
                for split in ("fit", "cal", "val", "test")
            },
            "all_exported_knp_vs_numpy_zero": all(
                split_results[s]["metrics"]["exported_knp_vs_numpy_mismatches"] == 0
                for s in ("fit", "cal", "val", "test")
            ),
            "all_exported_knp_vs_quantized_readout_zero": all(
                split_results[s]["metrics"]["exported_knp_vs_quantized_readout_mismatches"] == 0
                for s in ("fit", "cal", "val", "test")
            ),
            "hardware_audit_passed": bool(hardware_passed),
            "export_passed": bool(passed),
            "status": "verified" if passed else "failed",
            "physical_altai_validation": "not_performed",
        }
        _json_write(run_dir / "quantized_verification.json", quantized_verification)

        verification_path = run_dir / "verification.json"
        if passed:
            run["altai_export"] = {
                "spec": "altai_spec.npz",
                "hardware_audit_passed": True,
                "audit_report": "altai_spec_audit.json",
                "quantization_report": "quantization_report.json",
                "quantized_metrics": "quantized_metrics.json",
                "quantized_verification": "quantized_verification.json",
            }
            if isinstance(run.get("hardware_audit"), dict):
                run["hardware_audit"]["native_float_passed"] = run["hardware_audit"].get("passed")
                run["hardware_audit"]["quantized_export_passed"] = True
                run["hardware_audit"]["quantized_export_status"] = "altai_hardware_ready"
                run["hardware_audit"]["altai_spec_exported"] = True
            _json_write(run_dir / "run.json", run)
            if verification_path.is_file():
                verification = json.loads(verification_path.read_text(encoding="utf-8"))
                verification["altai_spec_exported"] = True
                verification["hardware_audit_quantized_passed"] = True
                verification["hardware_audit_passed"] = bool(run.get("hardware_audit", {}).get("passed", False))
                verification["exported_graph_equivalence"] = (
                    "verified: KNP CPU exported spec == NumPy spec == quantized reference "
                    "readout with zero mismatches on fit/cal/val/test"
                )
                verification["exported_graph_verification"] = {
                    split: {
                        "knp_vs_numpy_spec": split_results[split]["metrics"][
                            "exported_knp_vs_numpy_mismatches"
                        ],
                        "knp_vs_quantized_readout": split_results[split]["metrics"][
                            "exported_knp_vs_quantized_readout_mismatches"
                        ],
                    }
                    for split in ("fit", "cal", "val", "test")
                }
                verification["physical_altai_validation"] = {
                    "performed": False,
                    "status": "not_performed",
                    "reason": "No physical AltAI-2 processor or AltAI emulator backend in workspace.",
                }
                _json_write(verification_path, verification)
        else:
            (run_dir / "altai_spec.npz").unlink(missing_ok=True)
            run.pop("altai_export", None)
            if isinstance(run.get("hardware_audit"), dict):
                run["hardware_audit"]["quantized_export_passed"] = False
                run["hardware_audit"]["altai_spec_exported"] = False
                run["hardware_audit"]["quantized_export_status"] = "failed"
            _json_write(run_dir / "run.json", run)
            if verification_path.is_file():
                verification = json.loads(verification_path.read_text(encoding="utf-8"))
                verification["altai_spec_exported"] = False
                verification["hardware_audit_quantized_passed"] = bool(hardware_passed)
                verification["exported_graph_equivalence"] = "not verified: export checks failed"
                verification["exported_graph_verification"] = {
                    split: {
                        "knp_vs_numpy_spec": split_results[split]["metrics"]["exported_knp_vs_numpy_mismatches"],
                        "knp_vs_quantized_readout": split_results[split]["metrics"]["exported_knp_vs_quantized_readout_mismatches"],
                    }
                    for split in ("fit", "cal", "val", "test")
                }
                _json_write(verification_path, verification)

    print(
        f"quantized export audit_passed={passed} spec={'saved' if passed else 'not_saved'} "
        f"thresholds={quantized_thresholds.tolist()}"
    )
    for split in ("cal", "val", "test"):
        metrics = split_results[split]["metrics"]
        if n_outputs in (4, 32, 50):
            print(
                f"  {split}: macro_f1={metrics['macro_f1']:.4f} "
                f"acc={metrics['class_accuracy']:.4f} "
                f"knp_vs_numpy={metrics['exported_knp_vs_numpy_mismatches']} "
                f"knp_vs_ref={metrics['exported_knp_vs_quantized_readout_mismatches']}"
            )
        else:
            print(
                f"  {split}: f1={metrics['f1']:.4f} "
                f"acc={metrics['accuracy']:.4f} "
                f"knp_vs_numpy={metrics['exported_knp_vs_numpy_mismatches']} "
                f"knp_vs_ref={metrics['exported_knp_vs_quantized_readout_mismatches']}"
            )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
