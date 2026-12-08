from __future__ import annotations

from fastapi import APIRouter

from ..core.constants import API_PREFIX
from . import (
    events_routes,
    health_routes,
    reports_routes,
    session_routes,
    stream_routes,
    telemetry_routes,
    thresholds_routes,
)

api_router = APIRouter(prefix=API_PREFIX)
for _module in (
    health_routes,
    session_routes,
    telemetry_routes,
    events_routes,
    thresholds_routes,
    reports_routes,
    stream_routes,
):
    api_router.include_router(_module.router)

router = api_router

__all__ = ["api_router", "router"]
