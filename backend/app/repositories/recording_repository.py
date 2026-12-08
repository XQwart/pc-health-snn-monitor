from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from threading import Lock

from ..core.constants import (
    DEMO_DIR,
    DEMO_RECORDING_ID,
    LEGACY_DEMO_CSV,
    LEGACY_DEMO_RECORDING_ID,
    RECORDING_ID_PREFIX,
    RECORDING_PARSE_ERRORS,
    RECORDINGS_DIR,
    UPLOAD_ID_PREFIX,
    UPLOADS_DIR,
)
from ..exceptions.base_exceptions import BadRequestError, NotFoundError
from ..schemas.health_schemas import RecordingOut
from .recording_inspector import RecordingRecord, inspect_recording

logger = logging.getLogger(__name__)

_PRIMARY_DEMO_FILENAME = "pc2_demo_20261207.csv"
_MANIFEST_FILENAME = "manifest.json"
_UPLOAD_CSV_FILENAME = "data.csv"


class RecordingRepository:
    """Encapsulated catalog of demo, local, and uploaded Unified Format recordings."""

    _recordings: dict[str, RecordingRecord]
    _demo_dir: Path
    _legacy_demo_csv: Path
    _recordings_dir: Path
    _uploads_dir: Path
    _lock: Lock

    def __init__(
        self,
        *,
        uploads_dir: Path = UPLOADS_DIR,
        recordings_dir: Path = RECORDINGS_DIR,
        demo_dir: Path = DEMO_DIR,
        legacy_demo_csv: Path = LEGACY_DEMO_CSV,
        auto_load: bool = True,
    ) -> None:
        self._recordings = {}
        self._demo_dir = demo_dir
        self._legacy_demo_csv = legacy_demo_csv
        self._recordings_dir = recordings_dir
        self._uploads_dir = uploads_dir
        self._lock = Lock()
        if auto_load:
            self.load_catalog()

    def load_catalog(self) -> int:
        """Reload demo, local recordings, and persisted uploads in priority order."""
        loaded: dict[str, RecordingRecord] = {}
        self._load_demo_entries(loaded)
        self._load_directory_entries(
            loaded, self._recordings_dir, RECORDING_ID_PREFIX, is_uploaded=False
        )
        self._load_upload_entries(loaded)
        with self._lock:
            self._recordings = loaded
        return len(loaded)

    def inspect_file(
        self,
        path: Path,
        *,
        file_id: str,
        filename: str | None = None,
        is_uploaded: bool = False,
    ) -> RecordingRecord:
        return inspect_recording(
            path,
            file_id=file_id,
            filename=filename,
            is_uploaded=is_uploaded,
        )

    def register_record(self, record: RecordingRecord) -> RecordingRecord:
        with self._lock:
            self._recordings[record.file_id] = record
        return record

    def validate_file(self, file_id: str) -> RecordingRecord:
        """Re-validate a cataloged CSV on disk before replay starts."""
        current = self.get(file_id)
        refreshed = inspect_recording(
            current.path,
            file_id=current.file_id,
            filename=current.filename,
            is_uploaded=current.is_uploaded,
        )
        return self.register_record(refreshed)

    def list_recordings(self) -> list[RecordingOut]:
        with self._lock:
            return [record.info for record in self._recordings.values()]

    def get(self, file_id: str) -> RecordingRecord:
        with self._lock:
            record = self._recordings.get(file_id)
        if record is None:
            raise NotFoundError(f"Запись с file_id='{file_id}' не найдена.")
        return record

    def delete_uploaded(self, file_id: str) -> None:
        """Remove an uploaded recording from catalog and delete its stored files."""
        with self._lock:
            record = self._recordings.get(file_id)
            if record is None:
                raise NotFoundError(f"Запись с file_id='{file_id}' не найдена.")
            if not record.is_uploaded:
                raise BadRequestError(
                    f"Удаление доступно только для загруженных записей: '{file_id}'."
                )
            self._recordings.pop(file_id)

        self._cleanup_uploaded_files(record)

    def _try_register(
        self,
        target: dict[str, RecordingRecord],
        path: Path,
        file_id: str,
        filename: str,
        *,
        is_uploaded: bool = False,
    ) -> None:
        if file_id in target:
            return
        try:
            target[file_id] = inspect_recording(
                path,
                file_id=file_id,
                filename=filename,
                is_uploaded=is_uploaded,
            )
        except RECORDING_PARSE_ERRORS as exc:
            logger.warning("Skipping recording %s (%s): %s", file_id, path, exc)

    def _load_demo_entries(self, target: dict[str, RecordingRecord]) -> None:
        primary_demo = self._demo_dir / _PRIMARY_DEMO_FILENAME
        if primary_demo.is_file():
            self._try_register(
                target, primary_demo, DEMO_RECORDING_ID, primary_demo.name
            )
        if self._legacy_demo_csv.is_file():
            self._try_register(
                target,
                self._legacy_demo_csv,
                LEGACY_DEMO_RECORDING_ID,
                self._legacy_demo_csv.name,
            )
        if not self._demo_dir.is_dir():
            return
        for path in sorted(self._demo_dir.glob("*.csv")):
            if path.name == _PRIMARY_DEMO_FILENAME:
                continue
            self._try_register(
                target, path, f"{RECORDING_ID_PREFIX}{path.stem}", path.name
            )

    def _load_directory_entries(
        self,
        target: dict[str, RecordingRecord],
        directory: Path,
        prefix: str,
        *,
        is_uploaded: bool,
    ) -> None:
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.csv")):
            file_id = (
                path.stem
                if path.stem.startswith(prefix)
                else f"{prefix}{path.stem}"
            )
            self._try_register(
                target, path, file_id, path.name, is_uploaded=is_uploaded
            )

    def _load_upload_entries(self, target: dict[str, RecordingRecord]) -> None:
        if not self._uploads_dir.is_dir():
            return
        manifest_glob = f"{UPLOAD_ID_PREFIX}*/{_MANIFEST_FILENAME}"
        for manifest in sorted(self._uploads_dir.glob(manifest_glob)):
            self._load_manifest_upload(target, manifest)
        self._load_directory_entries(
            target, self._uploads_dir, UPLOAD_ID_PREFIX, is_uploaded=True
        )

    def _load_manifest_upload(
        self, target: dict[str, RecordingRecord], manifest: Path
    ) -> None:
        folder = manifest.parent
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            filename = payload["filename"]
        except RECORDING_PARSE_ERRORS as exc:
            logger.warning("Skipping upload %s: %s", folder.name, exc)
            return
        self._try_register(
            target,
            folder / _UPLOAD_CSV_FILENAME,
            folder.name,
            filename,
            is_uploaded=True,
        )

    def _cleanup_uploaded_files(self, record: RecordingRecord) -> None:
        uploads_root = self._uploads_dir.resolve()
        resolved_path = record.path.resolve()
        if not resolved_path.is_relative_to(uploads_root):
            return
        parent = resolved_path.parent
        if parent != uploads_root and parent.is_relative_to(uploads_root):
            shutil.rmtree(parent, ignore_errors=True)
            return
        resolved_path.unlink(missing_ok=True)
        if record.meta_path is not None:
            meta_resolved = record.meta_path.resolve()
            if meta_resolved.is_relative_to(uploads_root):
                meta_resolved.unlink(missing_ok=True)


__all__ = ["RecordingRecord", "RecordingRepository", "inspect_recording"]
