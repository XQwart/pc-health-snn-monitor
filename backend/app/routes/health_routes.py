import time

from fastapi import APIRouter, Request

from ..dependencies.config import ConfigDep
from ..dependencies.http import KnpHttpClientDep
from ..dependencies.services import SessionManagerDep
from ..schemas.health_schemas import (
    HealthResponse,
    ModelsListResponse,
    SystemInfoResponse,
)
from ..services.system_service import knp_health, system_info

router = APIRouter()


@router.get("/health")
async def health(
    request: Request, s: SessionManagerDep, client: KnpHttpClientDep
) -> HealthResponse:
    online, version, latency = await knp_health(client)
    state = s.snapshot()
    active = state["active_model"] if s.id else ("knp_snn" if online else "persistence")
    return {
        "status": "ok" if online else "degraded",
        "version": request.app.version,
        "uptime_s": time.monotonic() - request.app.state.started,
        "knp_connected": online,
        "knp_status": "online" if online else "offline",
        "knp_latency_ms": latency,
        "active_model": active,
        "model_version": version if active == "knp_snn" else "1.0",
        "live_sensors_available": request.app.state.has_cpu,
        "gpu_backend": s.device.get("gpu_backend"),
    }


@router.get("/system/info")
async def info(s: SessionManagerDep) -> SystemInfoResponse:
    return system_info(s)


@router.get("/models")
async def models(
    s: SessionManagerDep, client: KnpHttpClientDep, config: ConfigDep
) -> ModelsListResponse:
    online, version, _ = await knp_health(client)
    active = (
        s.snapshot()["active_model"]
        if s.id
        else ("knp_snn" if online else "persistence")
    )
    items = [
        {
            "id": "persistence",
            "name": "Persistence",
            "available": True,
            "version": "1.0",
            "endpoint": None,
            "description": "Последняя минутная температура",
        },
        {
            "id": "knp_snn",
            "name": "KNP SNN",
            "available": online,
            "version": version,
            "endpoint": config.knp_base_url + "/predict",
            "description": "Внешний сервис прогноза",
        },
    ]
    return {
        "active_model": active,
        "items": [dict(item, active=item["id"] == active) for item in items],
    }
