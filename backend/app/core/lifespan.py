from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from linux_sensors import Probe

from ..repositories.event_repository import EventRepository
from ..repositories.recording_repository import RecordingRepository
from ..repositories.telemetry_repository import TelemetryRepository
from ..services.alert_service import AlertService
from ..services.feature_pipeline_service import FeaturePipelineService
from ..services.import_service import ImportService
from ..services.predictor_service import KnpInferenceClient, PredictorRouter
from ..services.report_service import ReportService
from ..services.session_manager import SessionDependencies, SessionManager
from ..services.stream_broadcaster import StreamBroadcaster
from ..services.stream_service import StreamService
from ..services.system_service import SystemService
from .config import Config, get_config
from .constants import KNP_HEALTH_PROBE_TIMEOUT_S
from .http import create_knp_http_client
from .logger import setup_logging

logger = logging.getLogger(__name__)


async def _probe_initial_knp_health(
    predictor: PredictorRouter,
    timeout_s: float,
) -> None:
    try:
        await asyncio.wait_for(
            predictor.check_health(timeout_s=timeout_s),
            timeout=timeout_s,
        )
    except Exception as exc:
        logger.debug("Initial KNP health check skipped: %s", exc)


async def _teardown_resources(
    session_manager: SessionManager,
    telemetry_repo: TelemetryRepository,
    knp_http_client: httpx.AsyncClient,
    *,
    owns_http_client: bool,
) -> None:
    try:
        await session_manager.shutdown()
    except Exception:
        logger.exception("Failed to shut down SessionManager cleanly")

    try:
        telemetry_repo.close()
    except Exception:
        logger.exception("Failed to close TelemetryRepository cleanly")

    if owns_http_client:
        try:
            await knp_http_client.aclose()
        except Exception:
            logger.exception("Failed to close KNP HTTP client cleanly")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize application singletons on startup and release resources on exit."""
    config: Config = getattr(app.state, "config", None) or get_config()
    setup_logging(level=config.log_level, logs_dir=config.logs_dir)

    external_client: httpx.AsyncClient | None = getattr(
        app.state, "external_knp_http_client", None
    )
    owns_http_client = external_client is None
    knp_http_client = (
        external_client
        if external_client is not None
        else create_knp_http_client(config)
    )
    probe_factory = getattr(app.state, "probe_factory", Probe)

    recording_repo = RecordingRepository(
        uploads_dir=config.uploads_dir,
        recordings_dir=config.recordings_dir,
        demo_dir=config.demo_dir,
        auto_load=False,
    )
    await asyncio.to_thread(recording_repo.load_catalog)

    telemetry_repo = TelemetryRepository()
    event_repo = EventRepository()
    stream_broadcaster = StreamBroadcaster(maxsize=config.ws_queue_maxsize)
    feature_pipeline = FeaturePipelineService()
    alert_service = AlertService(event_repo)
    knp_client = KnpInferenceClient(knp_http_client, base_url=config.knp_base_url)
    predictor_router = PredictorRouter(
        knp_client,
        retry_cooldown_s=config.knp_retry_cooldown_s,
    )
    system_service = SystemService(
        config,
        recordings=recording_repo,
        predictor=predictor_router,
        probe_factory=probe_factory,
    )
    await system_service.discover_host()
    await _probe_initial_knp_health(
        predictor_router,
        min(config.knp_timeout_s, KNP_HEALTH_PROBE_TIMEOUT_S),
    )

    session_deps = SessionDependencies(
        config=config,
        recordings=recording_repo,
        telemetry_repo=telemetry_repo,
        event_repo=event_repo,
        feature_pipeline=feature_pipeline,
        predictor=predictor_router,
        alert_service=alert_service,
        broadcaster=stream_broadcaster,
        system_service=system_service,
        probe_factory=probe_factory,
    )
    session_manager = SessionManager(session_deps)
    stream_service = StreamService(session_manager, session_deps)
    import_service = ImportService(recording_repo, config)
    report_service = ReportService(telemetry_repo, event_repo)

    app.state.config = config
    app.state.knp_http_client = knp_http_client
    app.state.event_repo = event_repo
    app.state.telemetry_repo = telemetry_repo
    app.state.recording_repo = recording_repo
    app.state.stream_broadcaster = stream_broadcaster
    app.state.feature_pipeline = feature_pipeline
    app.state.alert_service = alert_service
    app.state.predictor_router = predictor_router
    app.state.system_service = system_service
    app.state.session_manager = session_manager
    app.state.stream_service = stream_service
    app.state.import_service = import_service
    app.state.report_service = report_service

    logger.info("Application started successfully")
    try:
        yield
    finally:
        await _teardown_resources(
            session_manager,
            telemetry_repo,
            knp_http_client,
            owns_http_client=owns_http_client,
        )
        logger.info("Application stopped cleanly")
