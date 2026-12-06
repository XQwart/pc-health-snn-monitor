"""Real-time 1-second to 1-minute telemetry feature preparation package.

Public API for backend live monitoring, CSV replay, baseline calibration, and batch parity checks.
"""
from __future__ import annotations

from .baseline import fit_baseline_from_csv, fit_baseline_from_records
from .batch import compare_streaming_vs_batch, process_batch, process_csv_batch
from .models import DeviceBaseline, MinuteFeatureRecord, ParityReport, ProcessorConfig
from .processor import MinuteFeatureProcessor, RealtimeFeaturePipeline
from .schema import (
    CORE_MODEL_FEATURES,
    DERIVED_FLOAT_FIELDS,
    FEATURES,
    FIELDS,
    FILL_LIMIT_MIN,
    FILLED_FIELDS,
    FORMAT_VERSION,
    GPU_MODEL_FEATURES,
    MIN_SAMPLES_PER_MIN,
    SPEC,
    STAGES,
)

__all__ = [
    "CORE_MODEL_FEATURES",
    "DERIVED_FLOAT_FIELDS",
    "DeviceBaseline",
    "FEATURES",
    "FIELDS",
    "FILL_LIMIT_MIN",
    "FILLED_FIELDS",
    "FORMAT_VERSION",
    "GPU_MODEL_FEATURES",
    "MIN_SAMPLES_PER_MIN",
    "MinuteFeatureProcessor",
    "MinuteFeatureRecord",
    "ParityReport",
    "ProcessorConfig",
    "RealtimeFeaturePipeline",
    "SPEC",
    "STAGES",
    "compare_streaming_vs_batch",
    "fit_baseline_from_csv",
    "fit_baseline_from_records",
    "process_batch",
    "process_csv_batch",
]
