from __future__ import annotations

import asyncio
import csv
import time
from collections.abc import AsyncIterator, Mapping
from io import TextIOWrapper
from pathlib import Path
from typing import Any

from unified_format import unified_format as uf

from ...core.constants import (
    DEFAULT_REPLAY_SPEED,
    PERCENT_PRECISION,
    PERCENT_SCALE,
    RECORDING_ID_PREFIX,
)
from ...core.numeric import validate_replay_speed
from ...repositories.recording_inspector import RecordingRecord, inspect_recording
from ...schemas.common_schemas import ProgressOut
from ...schemas.session_schemas import SourceModeEnum
from .base import (
    PlaybackGate,
    SourceMetadata,
    SourceSample,
    TelemetrySource,
    extract_hardware_thresholds,
)

_METADATA_FIELDS: tuple[str, ...] = tuple(
    uf.FIELDS[: len(uf.FIELDS) - len(uf.FEATURES)]
)


def parse_unified_row(raw_row: Mapping[str, str]) -> dict[str, Any]:
    """Convert one Unified Format v1.0 csv.DictReader row into typed values."""
    tick: dict[str, Any] = {field: raw_row[field] for field in _METADATA_FIELDS}
    for field in uf.FEATURES:
        value = uf.num(raw_row.get(field, ""))
        if value is not None and uf.SPEC[field][0] == "int":
            tick[field] = int(value)
        else:
            tick[field] = value
    return tick


class CsvReplaySource(TelemetrySource):
    """Paced replay source reading Unified Format CSV files (step_s=1 or step_s=60)."""

    mode: SourceModeEnum = SourceModeEnum.REPLAY

    _record: RecordingRecord | None
    _path: Path
    _speed: float
    _loop: bool
    _gate: PlaybackGate
    _metadata: SourceMetadata | None
    _current_row: int
    _total_rows: int | None
    _active_stream: TextIOWrapper | None

    def __init__(
        self,
        recording: RecordingRecord | Path,
        *,
        speed: float = DEFAULT_REPLAY_SPEED,
        loop: bool = False,
    ) -> None:
        self._speed = validate_replay_speed(speed)
        self._loop = bool(loop)
        if isinstance(recording, RecordingRecord):
            self._record = recording
            self._path = recording.path
            self._total_rows = recording.info.rows
        else:
            self._record = None
            self._path = Path(recording)
            self._total_rows = None
        self._gate = PlaybackGate()
        self._metadata = None
        self._current_row = 0
        self._active_stream = None

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def loop(self) -> bool:
        return self._loop

    @property
    def step_s(self) -> int:
        if self._metadata is not None:
            return self._metadata.step_s
        return self._record.step_s if self._record is not None else 1

    @property
    def metadata(self) -> SourceMetadata | None:
        return self._metadata

    async def open(self) -> SourceMetadata:
        if self._metadata is not None:
            return self._metadata
        if self._record is None:
            file_id = f"{RECORDING_ID_PREFIX}{self._path.stem}"
            self._record = await asyncio.to_thread(
                inspect_recording,
                self._path,
                file_id=file_id,
            )
        if not self._record.path.is_file():
            raise FileNotFoundError(f"Файл записи не найден: {self._record.path}")

        self._total_rows = self._record.info.rows
        self._metadata = SourceMetadata(
            device=self._record.device.model_copy(),
            hardware_thresholds=extract_hardware_thresholds(
                self._record.hardware_thresholds
            ),
            step_s=self._record.step_s,
            total_rows=self._total_rows,
            available_fields=tuple(self._record.fields_available),
        )
        return self._metadata

    def set_speed(self, speed: float) -> None:
        self._speed = validate_replay_speed(speed)
        self._gate.bump_clock()

    def pause(self) -> None:
        self._gate.pause()

    def resume(self) -> None:
        self._gate.resume()

    def request_stop(self) -> None:
        self._gate.request_stop()

    def progress(self) -> ProgressOut | None:
        total = self._total_rows
        percent = (
            round(
                min(PERCENT_SCALE, PERCENT_SCALE * self._current_row / total),
                PERCENT_PRECISION,
            )
            if total is not None and total > 0
            else None
        )
        return ProgressOut(
            current_row=self._current_row,
            total_rows=total,
            percent=percent,
            elapsed_s=self._gate.elapsed_s,
        )

    async def iter_samples(self) -> AsyncIterator[SourceSample]:
        if self._metadata is None:
            await self.open()
        self._gate.start_clock()
        cycle = 0
        try:
            while not self._gate.stopped:
                emitted = 0
                async for sample in self._iter_pass(cycle):
                    emitted += 1
                    yield sample
                if not self._loop or self._gate.stopped or emitted == 0:
                    break
                cycle += 1
        finally:
            self._gate.stop_clock()
            self._close_active_stream()

    async def _iter_pass(self, cycle: int) -> AsyncIterator[SourceSample]:
        total = self._total_rows
        generation = -1
        deadline = 0.0
        with self._path.open(encoding="utf-8-sig", newline="") as stream:
            self._active_stream = stream
            try:
                for row_index, raw_row in enumerate(csv.DictReader(stream), start=1):
                    if not await self._gate.wait_until_ready():
                        return
                    if generation != self._gate.clock_generation:
                        deadline = time.monotonic()
                        generation = self._gate.clock_generation

                    tick = parse_unified_row(raw_row)
                    self._current_row = row_index
                    yield SourceSample(
                        row=tick,
                        row_index=row_index,
                        total_rows=total,
                        looped=(cycle > 0 and row_index == 1),
                    )
                    if not await self._pace_after_row(row_index, deadline, generation):
                        return
                    deadline += 1.0 / self._speed
            finally:
                self._active_stream = None

    async def _pace_after_row(
        self,
        row_index: int,
        deadline: float,
        generation: int,
    ) -> bool:
        is_last_row = self._total_rows is not None and row_index >= self._total_rows
        if is_last_row and not self._loop:
            return True
        next_deadline = deadline + (1.0 / self._speed)
        return await self._gate.sleep_until(next_deadline, generation)

    def _close_active_stream(self) -> None:
        stream = self._active_stream
        self._active_stream = None
        if stream is not None and not stream.closed:
            stream.close()

    async def close(self) -> None:
        self._gate.request_stop()
        self._close_active_stream()
