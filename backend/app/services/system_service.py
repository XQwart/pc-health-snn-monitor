import asyncio
import logging
import time
from typing import Literal

import httpx
from linux_sensors import Probe
from pydantic import BaseModel, ConfigDict
from telemetry_importer.registry import default_registry

from ..schemas.health_schemas import Device


class KnpHealth(BaseModel):
    model_config = ConfigDict(strict=True)
    ready: bool
    status: str
    model_version: str | None = None
    model_name: Literal["knp_snn"] | None = None


async def knp_health(client):
    start = time.monotonic()
    try:
        response = await client.get("/health")
        response.raise_for_status()
        data = KnpHealth.model_validate(response.json())
        if data.ready and data.status == "ok":
            return (
                True,
                data.model_version,
                round((time.monotonic() - start) * 1000, 2),
            )
    except (httpx.HTTPError, AttributeError, ValueError):
        pass
    return False, None, None


def system_info(s):
    return {
        "device": s.device,
        "hardware_thresholds": s.hardware_thresholds,
        "fields_available": s.fields,
        "supported_import_sources": ["auto", "unified", *default_registry.names()],
        "available_recordings": [r.info for r in s.catalog.values()],
    }


async def discover_host(session):
    def discover():
        probe = Probe()
        try:
            meta = probe.device()
            device = Device(
                **meta,
                device_id="pc1",
                device_type=meta.get("type"),
                gpu_backend=probe.gpu_backend,
                admin_rights=probe.admin_rights,
            )
            return device.model_dump(), list(probe.available), dict(probe.thresholds)
        finally:
            probe.close()

    try:
        # Discovery and live acquisition must not manage the same GPU handle concurrently.
        async with session.probe_lock:
            session.host_info = await asyncio.to_thread(discover)
        if session.id is None:
            session.use_host_info()
            session.stream.publish("status", session.snapshot())
    except (OSError, RuntimeError, ImportError) as exc:
        logging.getLogger("pc_health").warning("Host inventory unavailable: %s", exc)
