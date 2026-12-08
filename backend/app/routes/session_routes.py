from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from ..dependencies.config import ConfigDep
from ..dependencies.services import SessionManagerDep
from ..schemas.session_schemas import (
    Live,
    Replay,
    SessionStateOut,
    Source,
    SpeedChange,
    UploadConversionResponse,
)
from ..services.import_service import import_upload

router = APIRouter()


@router.get("/session/state")
async def state(s: SessionManagerDep) -> SessionStateOut:
    return s.snapshot()


@router.post("/session/start-live")
async def live(options: Live, s: SessionManagerDep) -> SessionStateOut:
    return await s.start(options)


@router.post("/session/start-replay")
async def replay(options: Replay, s: SessionManagerDep) -> SessionStateOut:
    return await s.start(options)


def control(action):
    async def handler(s: SessionManagerDep) -> SessionStateOut:
        return await s.control(action)

    router.add_api_route("/session/" + action, handler, methods=["POST"], name=action)


for action in ("pause", "resume", "stop", "reset"):
    control(action)


@router.patch("/session/speed")
async def speed(body: SpeedChange, s: SessionManagerDep) -> SessionStateOut:
    return await s.control("speed", body.speed)


@router.post("/session/upload", status_code=201)
async def upload(
    s: SessionManagerDep,
    config: ConfigDep,
    file: Annotated[UploadFile, File()],
    meta_file: Annotated[UploadFile | None, File()] = None,
    enrich_gpu_file: Annotated[UploadFile | None, File()] = None,
    source: Annotated[Source, Form()] = "auto",
    device_id: str = Form("pc1", pattern=r"^pc\d+$"),
    timezone: str | None = Form(None),
    allow_partial: bool = Form(False),
    auto_start: bool = Form(False),
    speed: float = Form(10, ge=0.5, le=120),
) -> UploadConversionResponse:
    return await import_upload(
        s,
        s.catalog.uploads,
        config.max_upload_bytes,
        file,
        meta_file,
        enrich_gpu_file,
        source,
        device_id,
        timezone or config.default_timezone,
        allow_partial,
        auto_start,
        speed,
    )
