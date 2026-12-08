from .csv_replay_source import CsvReplaySource


class ImportedLogSource(CsvReplaySource):
    """Converted logs use exactly the same Unified CSV reader and replay clock."""

    mode = "uploaded"
