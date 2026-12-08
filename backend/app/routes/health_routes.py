from __future__ import annotations

from fastapi import APIRouter, status

from ..dependencies import SessionManagerDep, SystemServiceDep
from ..schemas import HealthResponse, ModelsListResponse, SystemInfoResponse

router = APIRouter(tags=["system"])


@router.get("/health", status_code=status.HTTP_200_OK)
async def get_health(
    session_manager: SessionManagerDep,
    system_service: SystemServiceDep,
) -> HealthResponse:
    knp_status = await system_service.check_knp_health()
    return system_service.build_health(
        session_state=session_manager.snapshot(),
        knp_status=knp_status,
    )


@router.get("/system/info", status_code=status.HTTP_200_OK)
async def get_system_info(
    session_manager: SessionManagerDep,
    system_service: SystemServiceDep,
) -> SystemInfoResponse:
    return system_service.build_system_info(
        session_state=session_manager.snapshot(),
        fields_available=session_manager.fields_available,
        hardware_thresholds=session_manager.hardware_thresholds,
    )


@router.get("/models", status_code=status.HTTP_200_OK)
async def get_models(
    session_manager: SessionManagerDep,
    system_service: SystemServiceDep,
) -> ModelsListResponse:
    knp_status = await system_service.check_knp_health()
    return system_service.build_models_list(
        session_state=session_manager.snapshot(),
        knp_status=knp_status,
    )
