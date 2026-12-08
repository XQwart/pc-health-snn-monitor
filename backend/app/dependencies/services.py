from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, File, Form, UploadFile
from fastapi.requests import HTTPConnection

from ..core.constants import (
    DEFAULT_DEVICE_ID,
    DEFAULT_REPLAY_SPEED,
    DEVICE_ID_PATTERN,
    MAX_REPLAY_SPEED,
    MIN_REPLAY_SPEED,
)
from ..schemas.common_schemas import ImportSource
from ..services.import_service import ImportService, UploadParams
from ..services.predictor_service import PredictorRouter
from ..services.report_service import ReportService
from ..services.session_manager import SessionManager
from ..services.stream_broadcaster import StreamBroadcaster
from ..services.stream_service import StreamService
from ..services.system_service import SystemService
from .config import ConfigDep


@dataclass(frozen=True, slots=True)
class _UploadFiles:
    file: UploadFile
    meta_file: UploadFile | None = None
    enrich_gpu_file: UploadFile | None = None


@dataclass(frozen=True, slots=True)
class _UploadSourceFields:
    source: ImportSource = "auto"
    device_id: str = DEFAULT_DEVICE_ID
    timezone: str | None = None


@dataclass(frozen=True, slots=True)
class _UploadPlaybackFields:
    allow_partial: bool = False
    auto_start: bool = False
    speed: float = DEFAULT_REPLAY_SPEED


def _parse_upload_files(
    file: Annotated[UploadFile, File()],
    meta_file: Annotated[UploadFile | None, File()] = None,
    enrich_gpu_file: Annotated[UploadFile | None, File()] = None,
) -> _UploadFiles:
    return _UploadFiles(
        file=file,
        meta_file=meta_file,
        enrich_gpu_file=enrich_gpu_file,
    )


def _parse_upload_source_fields(
    source: Annotated[ImportSource, Form()] = "auto",
    device_id: Annotated[str, Form(pattern=DEVICE_ID_PATTERN)] = DEFAULT_DEVICE_ID,
    timezone: Annotated[str | None, Form()] = None,
) -> _UploadSourceFields:
    return _UploadSourceFields(
        source=source,
        device_id=device_id,
        timezone=timezone,
    )


def _parse_upload_playback_fields(
    allow_partial: Annotated[bool, Form()] = False,
    auto_start: Annotated[bool, Form()] = False,
    speed: Annotated[
        float,
        Form(ge=MIN_REPLAY_SPEED, le=MAX_REPLAY_SPEED),
    ] = DEFAULT_REPLAY_SPEED,
) -> _UploadPlaybackFields:
    return _UploadPlaybackFields(
        allow_partial=allow_partial,
        auto_start=auto_start,
        speed=speed,
    )


def parse_upload_form(
    config: ConfigDep,
    files: Annotated[_UploadFiles, Depends(_parse_upload_files)],
    source_fields: Annotated[
        _UploadSourceFields, Depends(_parse_upload_source_fields)
    ],
    playback_fields: Annotated[
        _UploadPlaybackFields, Depends(_parse_upload_playback_fields)
    ],
) -> UploadParams:
    return UploadParams(
        file=files.file,
        meta_file=files.meta_file,
        enrich_gpu_file=files.enrich_gpu_file,
        source=source_fields.source,
        device_id=source_fields.device_id,
        timezone=source_fields.timezone or config.default_timezone,
        allow_partial=playback_fields.allow_partial,
        auto_start=playback_fields.auto_start,
        speed=playback_fields.speed,
    )


def get_session_manager(conn: HTTPConnection) -> SessionManager:
    return conn.app.state.session_manager


def get_import_service(conn: HTTPConnection) -> ImportService:
    return conn.app.state.import_service


def get_report_service(conn: HTTPConnection) -> ReportService:
    return conn.app.state.report_service


def get_system_service(conn: HTTPConnection) -> SystemService:
    return conn.app.state.system_service


def get_stream_broadcaster(conn: HTTPConnection) -> StreamBroadcaster:
    return conn.app.state.stream_broadcaster


def get_stream_service(conn: HTTPConnection) -> StreamService:
    return conn.app.state.stream_service


def get_predictor_router(conn: HTTPConnection) -> PredictorRouter:
    return conn.app.state.predictor_router


SessionManagerDep = Annotated[SessionManager, Depends(get_session_manager)]
ImportServiceDep = Annotated[ImportService, Depends(get_import_service)]
ReportServiceDep = Annotated[ReportService, Depends(get_report_service)]
SystemServiceDep = Annotated[SystemService, Depends(get_system_service)]
StreamBroadcasterDep = Annotated[StreamBroadcaster, Depends(get_stream_broadcaster)]
StreamServiceDep = Annotated[StreamService, Depends(get_stream_service)]
PredictorRouterDep = Annotated[PredictorRouter, Depends(get_predictor_router)]
UploadFormDep = Annotated[UploadParams, Depends(parse_upload_form)]
