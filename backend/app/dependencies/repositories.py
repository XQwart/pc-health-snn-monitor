from __future__ import annotations

from typing import Annotated

from fastapi import Depends
from fastapi.requests import HTTPConnection

from ..repositories.event_repository import EventRepository
from ..repositories.recording_repository import RecordingRepository
from ..repositories.telemetry_repository import TelemetryRepository


def get_event_repo(conn: HTTPConnection) -> EventRepository:
    return conn.app.state.event_repo


def get_telemetry_repo(conn: HTTPConnection) -> TelemetryRepository:
    return conn.app.state.telemetry_repo


def get_recording_repo(conn: HTTPConnection) -> RecordingRepository:
    return conn.app.state.recording_repo


EventRepoDep = Annotated[EventRepository, Depends(get_event_repo)]
TelemetryRepoDep = Annotated[TelemetryRepository, Depends(get_telemetry_repo)]
RecordingRepoDep = Annotated[RecordingRepository, Depends(get_recording_repo)]
