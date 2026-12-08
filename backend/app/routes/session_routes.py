from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, status

from ..dependencies import ImportServiceDep, SessionManagerDep, UploadFormDep
from ..schemas import (
    SessionStateOut,
    SpeedUpdateRequest,
    StartLiveRequest,
    StartReplayRequest,
    UploadConversionResponse,
)

router = APIRouter(prefix="/session", tags=["session"])


@router.get("/state", status_code=status.HTTP_200_OK)
async def get_session_state(
    session_manager: SessionManagerDep,
) -> SessionStateOut:
    return session_manager.snapshot()


@router.post("/start-live", status_code=status.HTTP_200_OK)
async def start_live_session(
    session_manager: SessionManagerDep,
    options: Annotated[StartLiveRequest | None, Body()] = None,
) -> SessionStateOut:
    return await session_manager.start_live(options or StartLiveRequest())


@router.post("/start-replay", status_code=status.HTTP_200_OK)
async def start_replay_session(
    options: StartReplayRequest,
    session_manager: SessionManagerDep,
) -> SessionStateOut:
    return await session_manager.start_replay(options)


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_telemetry_log(
    params: UploadFormDep,
    session_manager: SessionManagerDep,
    import_service: ImportServiceDep,
) -> UploadConversionResponse:
    start_callback = (
        (lambda record: session_manager.start_uploaded(record, speed=params.speed))
        if params.auto_start
        else None
    )
    return await import_service.import_upload(params, start_session=start_callback)


@router.post("/pause", status_code=status.HTTP_200_OK)
async def pause_session(session_manager: SessionManagerDep) -> SessionStateOut:
    return await session_manager.pause()


@router.post("/resume", status_code=status.HTTP_200_OK)
async def resume_session(session_manager: SessionManagerDep) -> SessionStateOut:
    return await session_manager.resume()


@router.post("/stop", status_code=status.HTTP_200_OK)
async def stop_session(session_manager: SessionManagerDep) -> SessionStateOut:
    return await session_manager.stop()


@router.post("/reset", status_code=status.HTTP_200_OK)
async def reset_session(session_manager: SessionManagerDep) -> SessionStateOut:
    return await session_manager.reset()


@router.patch("/speed", status_code=status.HTTP_200_OK)
async def update_session_speed(
    body: SpeedUpdateRequest,
    session_manager: SessionManagerDep,
) -> SessionStateOut:
    return await session_manager.set_speed(body.speed)
