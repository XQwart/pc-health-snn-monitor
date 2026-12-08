from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, get_args

from fastapi import UploadFile
from telemetry_importer.models import PipelineConfig
from telemetry_importer.parsing import resolve_timezone
from telemetry_importer.pipeline import ConversionError, TelemetryPipeline

from ..core.config import Config
from ..core.constants import (
    DEFAULT_DEVICE_ID,
    DEFAULT_REPLAY_SPEED,
    DEVICE_ID_PATTERN,
    RECORDING_PARSE_ERRORS,
    SIDECAR_SUFFIX,
    UPLOAD_CHUNK_SIZE_BYTES,
    UPLOAD_ID_PREFIX,
)
from ..core.ids import new_id
from ..core.numeric import validate_replay_speed
from ..exceptions.base_exceptions import (
    AppError,
    BadRequestError,
    PayloadTooLargeError,
    UnprocessableEntityError,
)
from ..repositories.recording_inspector import RecordingRecord
from ..repositories.recording_repository import RecordingRepository
from ..schemas.common_schemas import ImportSource, IssueOut
from ..schemas.session_schemas import SessionStateOut, UploadConversionResponse

_HEADER_PEEK_BYTES: int = 1024
_UNIFIED_HEADER_PREFIX: bytes = b"timestamp,device_id,source,stage,"
_UTF8_BOM: bytes = b"\xef\xbb\xbf"
_DEFAULT_UPLOAD_FILENAME: str = "upload.csv"
_STAGING_DIR_PREFIX: str = "staging_"
_RAW_INPUT_NAME: str = "raw_input"
_STAGED_META_NAME: str = "staged.meta.json"
_ENRICH_GPU_NAME: str = "enrich_gpu"
_AUTO_SOURCE_NAME: str = "auto"
_UNIFIED_ADAPTER_NAME: str = "unified"
_UNIFIED_TOOL_NAME: str = "Unified Format v1.0"
_CONVERT_TASK_NAME: str = "import-convert"
_DEVICE_ID_RE: re.Pattern[str] = re.compile(DEVICE_ID_PATTERN)
_SUPPORTED_SOURCES: frozenset[str] = frozenset(get_args(ImportSource))


@dataclass(slots=True)
class UploadParams:
    file: UploadFile
    meta_file: UploadFile | None = None
    enrich_gpu_file: UploadFile | None = None
    source: ImportSource = "auto"
    device_id: str = DEFAULT_DEVICE_ID
    timezone: str | None = None
    allow_partial: bool = False
    auto_start: bool = False
    speed: float = DEFAULT_REPLAY_SPEED


@dataclass(frozen=True, slots=True)
class _StagedUpload:
    staging_dir: Path
    file_id: str
    filename: str
    raw_input: Path
    meta_input: Path | None
    enrich_gpu_input: Path | None


@dataclass(frozen=True, slots=True)
class _ConversionArtifacts:
    staged_csv: Path
    staged_meta: Path | None
    adapter_name: str
    tool_name: str
    issues: list[IssueOut]


@dataclass(frozen=True, slots=True)
class _ConvertedUpload:
    staged_csv: Path
    staged_meta: Path | None
    record: RecordingRecord
    response: UploadConversionResponse


def _sanitize_filename(raw_name: str | None) -> str:
    candidate = (raw_name or _DEFAULT_UPLOAD_FILENAME).replace("\\", "/")
    return Path(candidate).name or _DEFAULT_UPLOAD_FILENAME


def _serialize_issues(raw_issues: Sequence[Any] | None) -> list[IssueOut]:
    if not raw_issues:
        return []
    return [IssueOut.model_validate(issue) for issue in raw_issues]


def _has_unified_header(path: Path) -> bool:
    with path.open("rb") as stream:
        head = stream.read(_HEADER_PEEK_BYTES).removeprefix(_UTF8_BOM)
    return head.startswith(_UNIFIED_HEADER_PREFIX)


def _validate_upload_params(params: UploadParams, default_timezone: str) -> str:
    if params.source not in _SUPPORTED_SOURCES:
        raise BadRequestError(f"Неподдерживаемый источник импорта: '{params.source}'.")
    if not _DEVICE_ID_RE.fullmatch(params.device_id):
        raise BadRequestError(
            f"Некорректный device_id='{params.device_id}': ожидается формат pcN."
        )
    validate_replay_speed(params.speed, error_cls=BadRequestError)
    timezone_name = (params.timezone or "").strip() or default_timezone
    try:
        resolve_timezone(timezone_name)
    except (ValueError, KeyError) as exc:
        raise BadRequestError(f"Неизвестный часовой пояс: '{timezone_name}'.") from exc
    return timezone_name


class ImportService:
    """Streams, validates, converts, and atomically publishes uploaded logs."""

    _recordings: RecordingRepository
    _config: Config
    _pipeline: TelemetryPipeline
    _uploads_dir: Path
    _max_upload_bytes: int

    def __init__(
        self,
        recordings: RecordingRepository,
        config: Config,
        *,
        pipeline: TelemetryPipeline | None = None,
        uploads_dir: Path | None = None,
        max_upload_bytes: int | None = None,
    ) -> None:
        self._recordings = recordings
        self._config = config
        self._pipeline = pipeline or TelemetryPipeline()
        self._uploads_dir = uploads_dir or config.uploads_dir
        self._max_upload_bytes = (
            max_upload_bytes
            if max_upload_bytes is not None
            else config.max_upload_bytes
        )

    async def import_upload(
        self,
        params: UploadParams,
        *,
        start_session: Callable[[RecordingRecord], Awaitable[SessionStateOut]]
        | None = None,
    ) -> UploadConversionResponse:
        """Stage, convert, validate, and atomically register an uploaded log file."""
        timezone_name = _validate_upload_params(params, self._config.default_timezone)
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=_STAGING_DIR_PREFIX, dir=self._uploads_dir)
        )
        try:
            staged = await self._stage_files(params, staging_dir)
            converted = await self._convert_shielded(staged, params, timezone_name)
            record = self._publish_atomic(converted)
            if params.auto_start and start_session is not None:
                return await self._start_published_session(
                    record,
                    converted.response,
                    start_session,
                )
            return converted.response
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    async def _stage_files(
        self,
        params: UploadParams,
        staging_dir: Path,
    ) -> _StagedUpload:
        remaining = self._max_upload_bytes
        raw_input = staging_dir / _RAW_INPUT_NAME
        remaining -= await self._stream_part(params.file, raw_input, remaining)

        meta_input: Path | None = None
        if params.meta_file is not None:
            meta_input = staging_dir / _STAGED_META_NAME
            remaining -= await self._stream_part(
                params.meta_file,
                meta_input,
                remaining,
            )

        enrich_gpu_input: Path | None = None
        if params.enrich_gpu_file is not None:
            enrich_gpu_input = staging_dir / _ENRICH_GPU_NAME
            await self._stream_part(params.enrich_gpu_file, enrich_gpu_input, remaining)

        return _StagedUpload(
            staging_dir=staging_dir,
            file_id=new_id(UPLOAD_ID_PREFIX),
            filename=_sanitize_filename(params.file.filename),
            raw_input=raw_input,
            meta_input=meta_input,
            enrich_gpu_input=enrich_gpu_input,
        )

    async def _stream_part(
        self,
        upload: UploadFile,
        target: Path,
        remaining_budget: int,
    ) -> int:
        part_bytes = 0
        with target.open("wb") as stream:
            while chunk := await upload.read(UPLOAD_CHUNK_SIZE_BYTES):
                part_bytes += len(chunk)
                if part_bytes > remaining_budget:
                    raise PayloadTooLargeError()
                stream.write(chunk)
        if part_bytes == 0:
            raise BadRequestError("Загруженный файл пуст.")
        return part_bytes

    async def _convert_shielded(
        self,
        staged: _StagedUpload,
        params: UploadParams,
        timezone_name: str,
    ) -> _ConvertedUpload:
        task = asyncio.create_task(
            asyncio.to_thread(
                self._convert_and_validate,
                staged,
                params,
                timezone_name,
            ),
            name=_CONVERT_TASK_NAME,
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Wait for the worker thread to stop accessing staging_dir before cleanup.
            with suppress(Exception):
                await task
            raise

    def _convert_and_validate(
        self,
        staged: _StagedUpload,
        params: UploadParams,
        timezone_name: str,
    ) -> _ConvertedUpload:
        try:
            is_unified = params.source == _UNIFIED_ADAPTER_NAME or (
                params.source == _AUTO_SOURCE_NAME
                and _has_unified_header(staged.raw_input)
            )
            artifacts = (
                self._prepare_unified(staged)
                if is_unified
                else self._convert_third_party(staged, params, timezone_name)
            )
            record = self._recordings.inspect_file(
                artifacts.staged_csv,
                file_id=staged.file_id,
                filename=staged.filename,
                is_uploaded=True,
            )
            response = UploadConversionResponse(
                file_id=staged.file_id,
                filename=staged.filename,
                adapter_name=artifacts.adapter_name,
                tool_name=artifacts.tool_name,
                device_id=record.device.device_id,
                step_s=record.step_s,
                rows_written=record.info.rows,
                fields_available=list(record.fields_available),
                has_gpu=record.info.has_gpu,
                issues=artifacts.issues,
                session=None,
            )
            return _ConvertedUpload(
                staged_csv=artifacts.staged_csv,
                staged_meta=artifacts.staged_meta,
                record=record,
                response=response,
            )
        except AppError:
            raise
        except RECORDING_PARSE_ERRORS as exc:
            raise UnprocessableEntityError(str(exc), extra={"issues": []}) from exc

    def _prepare_unified(self, staged: _StagedUpload) -> _ConversionArtifacts:
        if staged.enrich_gpu_input is not None:
            raise UnprocessableEntityError(
                "Файл обогащения GPU применим только к стороннему логу.",
                extra={"issues": []},
            )
        staged_csv = staged.staging_dir / f"{staged.file_id}.csv"
        staged.raw_input.replace(staged_csv)

        staged_meta: Path | None = None
        if staged.meta_input is not None:
            staged_meta = staged_csv.with_suffix(SIDECAR_SUFFIX)
            staged.meta_input.replace(staged_meta)

        return _ConversionArtifacts(
            staged_csv=staged_csv,
            staged_meta=staged_meta,
            adapter_name=_UNIFIED_ADAPTER_NAME,
            tool_name=_UNIFIED_TOOL_NAME,
            issues=[],
        )

    def _convert_third_party(
        self,
        staged: _StagedUpload,
        params: UploadParams,
        timezone_name: str,
    ) -> _ConversionArtifacts:
        if staged.meta_input is not None:
            raise UnprocessableEntityError(
                "Файл метаданных (meta_file) применим только к Unified CSV.",
                extra={"issues": []},
            )
        pipeline_config = PipelineConfig(
            source=params.source,
            device_id=params.device_id,
            timezone=timezone_name,
            allow_partial=params.allow_partial,
            out_dir=staged.staging_dir,
            enrich_gpu_path=staged.enrich_gpu_input,
            write_report_json=False,
        )
        try:
            result = self._pipeline.run(staged.raw_input, pipeline_config)
        except ConversionError as exc:
            raw_issues = exc.report.issues if exc.report is not None else None
            issues = _serialize_issues(raw_issues)
            detail = str(exc).strip() or "Ошибка конвертации файла телеметрии."
            raise UnprocessableEntityError(
                detail,
                extra={"issues": [issue.model_dump(mode="json") for issue in issues]},
            ) from exc

        staged_csv = staged.staging_dir / f"{staged.file_id}.csv"
        staged_meta = staged_csv.with_suffix(SIDECAR_SUFFIX)
        result.csv_path.replace(staged_csv)
        result.meta_path.replace(staged_meta)

        report = result.report
        adapter_name = report.adapter_name if report is not None else params.source
        tool_name = report.tool_name if report is not None else params.source
        issues = _serialize_issues(report.issues if report is not None else None)
        return _ConversionArtifacts(
            staged_csv=staged_csv,
            staged_meta=staged_meta,
            adapter_name=adapter_name,
            tool_name=tool_name,
            issues=issues,
        )

    def _publish_atomic(self, converted: _ConvertedUpload) -> RecordingRecord:
        file_id = converted.record.file_id
        final_csv = self._uploads_dir / f"{file_id}.csv"
        final_meta = (
            self._uploads_dir / f"{file_id}{SIDECAR_SUFFIX}"
            if converted.staged_meta is not None
            else None
        )
        converted.staged_csv.replace(final_csv)
        try:
            if converted.staged_meta is not None and final_meta is not None:
                converted.staged_meta.replace(final_meta)
        except BaseException:
            final_csv.unlink(missing_ok=True)
            raise

        published_record = replace(
            converted.record,
            path=final_csv,
            meta_path=final_meta,
        )
        return self._recordings.register_record(published_record)

    async def _start_published_session(
        self,
        record: RecordingRecord,
        response: UploadConversionResponse,
        start_session: Callable[[RecordingRecord], Awaitable[SessionStateOut]],
    ) -> UploadConversionResponse:
        try:
            session_state = await start_session(record)
        except BaseException:
            self._recordings.delete_uploaded(record.file_id)
            raise
        return response.model_copy(update={"session": session_state})
