from __future__ import annotations

from ...schemas.session_schemas import SourceModeEnum
from .csv_replay_source import CsvReplaySource


class ImportedLogSource(CsvReplaySource):
    """Replay source for uploaded and converted Unified Format CSV recordings."""

    mode: SourceModeEnum = SourceModeEnum.UPLOADED
