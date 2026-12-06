"""Base contract for third-party telemetry log adapters.

To add a new monitoring program to the pipeline:
1. Subclass ``BaseAdapter``.
2. Implement ``probe()``, ``build_plan()``, and ``iter_rows()``.
3. Register the class via ``@register_adapter`` in ``adapters/__init__.py``.
"""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

from telemetry_importer.models import AdapterMetadata, Issue, MappingPlan, ParsedRow, PipelineConfig


@dataclass(slots=True)
class RawTable:
    """Decoded text representation of a raw CSV/text log file."""

    lines: list[str]
    encoding: str
    delimiter: str


@dataclass(slots=True)
class ParseStats:
    raw_rows_read: int = 0
    rows_skipped_non_data: int = 0
    rows_skipped_bad_timestamp: int = 0
    issues: list[Issue] | None = None

    def __post_init__(self) -> None:
        if self.issues is None:
            self.issues = []


class BaseAdapter(ABC):
    """Abstract adapter converting one monitoring tool's CSV into ParsedRow records."""

    metadata: AdapterMetadata

    @abstractmethod
    def probe(self, table: RawTable) -> float:
        """Return confidence score in [0.0, 1.0] that this file belongs to this adapter."""

    @abstractmethod
    def build_plan(self, table: RawTable, config: PipelineConfig) -> MappingPlan:
        """Inspect headers/preamble and produce an explicit, auditable MappingPlan."""

    @abstractmethod
    def iter_rows(
        self,
        table: RawTable,
        plan: MappingPlan,
        tz: dt.tzinfo,
        config: PipelineConfig,
        stats: ParseStats,
    ) -> Iterator[ParsedRow]:
        """Yield normalized ParsedRow records according to the MappingPlan."""
