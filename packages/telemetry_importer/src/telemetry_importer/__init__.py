"""Public API for the extensible third-party telemetry log import pipeline."""
from __future__ import annotations

import telemetry_importer.adapters  # noqa: F401
from telemetry_importer.adapters.base import BaseAdapter
from telemetry_importer.models import (
    AdapterMetadata,
    ColumnMapping,
    ConversionReport,
    ConversionResult,
    Issue,
    MappingPlan,
    PipelineConfig,
)
from telemetry_importer.pipeline import ConversionError, TelemetryPipeline, convert_file, inspect_file
from telemetry_importer.registry import AdapterRegistry, default_registry, register_adapter

__all__ = [
    "AdapterMetadata",
    "AdapterRegistry",
    "BaseAdapter",
    "ColumnMapping",
    "ConversionError",
    "ConversionReport",
    "ConversionResult",
    "Issue",
    "MappingPlan",
    "PipelineConfig",
    "TelemetryPipeline",
    "convert_file",
    "default_registry",
    "inspect_file",
    "register_adapter",
]
