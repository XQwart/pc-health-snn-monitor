import asyncio
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from linux_sensors import Probe, cpu_temperature_sources

from ..repositories.recording_repository import RecordingRepository
from ..services.session_manager import SessionManager
from ..services.system_service import discover_host
from .http import create_knp_http_client
from .logger import setup_logging


@asynccontextmanager
async def lifespan(app):
    state = app.state
    config = state.config
    setup_logging(config.log_level)
    state.started = time.monotonic()
    async with create_knp_http_client(config, state.transport) as client:
        state.knp_http_client = client
        catalog = await asyncio.to_thread(
            RecordingRepository,
            config.uploads_dir or config.data_dir / "uploads",
            config.data_dir / "recordings",
        )
        state.session = SessionManager(
            catalog, client, state.probe_factory, state.detector_factory
        )
        state.has_cpu = sys.platform.startswith("linux") and bool(
            cpu_temperature_sources(Path("/"))[0]
        )
        inventory = (
            asyncio.create_task(discover_host(state.session))
            if sys.platform.startswith("linux") and state.probe_factory is Probe
            else None
        )
        try:
            yield
        finally:
            await state.session.control("stop")
            state.session.telemetry.close()
            if inventory is not None:
                await inventory
