from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from linux_sensors import Probe

from .core.config import get_config
from .core.lifespan import lifespan
from .exceptions.handlers import init_exception_handlers
from .middlewares.logging_middleware import LogRequestsMiddleware
from .middlewares.upload_limit import UploadLimitMiddleware
from .routes import router
from .services.overheat_detector import default_detector_factory


def create_app(
    *,
    uploads=None,
    max_upload_bytes=None,
    probe_factory=Probe,
    detector_factory=default_detector_factory,
    transport=None,
):
    config = get_config().model_copy(deep=True)
    if uploads is not None:
        config.uploads_dir = uploads
    if max_upload_bytes is not None:
        config.max_upload_bytes = max_upload_bytes
    app = FastAPI(title="PC Health SNN Monitor", version="0.1.0", lifespan=lifespan)
    app.state.config = config
    app.state.probe_factory = probe_factory
    app.state.detector_factory = detector_factory
    app.state.transport = transport
    app.add_middleware(UploadLimitMiddleware, limit=config.max_upload_bytes)
    app.add_middleware(LogRequestsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type"],
    )
    init_exception_handlers(app)
    app.include_router(router)
    if config.serve_frontend:
        app.mount(
            "/", StaticFiles(directory=config.frontend_dir, html=True), name="frontend"
        )
    return app


app = create_app()
