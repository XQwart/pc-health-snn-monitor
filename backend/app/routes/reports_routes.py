from typing import Literal

from fastapi import APIRouter

from ..dependencies.services import SessionManagerDep
from ..services.report_service import export

router = APIRouter()


@router.get("/reports/export")
async def report(
    s: SessionManagerDep,
    format: Literal["json", "csv"] = "json",
    include_telemetry: bool = True,
):
    return export(s, format, include_telemetry)
