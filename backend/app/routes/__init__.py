from fastapi import APIRouter

from . import (
    events_routes,
    health_routes,
    reports_routes,
    session_routes,
    stream_routes,
    telemetry_routes,
    thresholds_routes,
)

router = APIRouter(prefix="/api/v1")
for module in (
    health_routes,
    session_routes,
    telemetry_routes,
    events_routes,
    thresholds_routes,
    reports_routes,
    stream_routes,
):
    router.include_router(module.router)
