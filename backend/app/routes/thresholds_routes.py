from __future__ import annotations

from fastapi import APIRouter, status

from ..dependencies import SessionManagerDep
from ..schemas import ThresholdsOut, ThresholdsUpdateRequest

router = APIRouter(tags=["thresholds"])


@router.get("/thresholds", status_code=status.HTTP_200_OK)
async def get_thresholds(session_manager: SessionManagerDep) -> ThresholdsOut:
    return session_manager.thresholds


@router.patch("/thresholds", status_code=status.HTTP_200_OK)
async def patch_thresholds(
    body: ThresholdsUpdateRequest,
    session_manager: SessionManagerDep,
) -> ThresholdsOut:
    return await session_manager.update_thresholds(body)
