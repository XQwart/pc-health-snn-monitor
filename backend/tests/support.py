from __future__ import annotations

import asyncio
import csv
import io
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
from app.core.config import Config
from app.core.constants import API_PREFIX, DEMO_DIR, LEGACY_DEMO_CSV, REPO_ROOT
from app.core.time_utils import format_utc_iso, parse_utc_iso
from app.main import create_app
from app.schemas.stream_events import StreamEnvelope, StreamEventType
from app.schemas.telemetry_schemas import ForecastOut, TelemetryMinuteOut
from fastapi import FastAPI

from unified_format import unified_format as uf

IMPORTER_EXAMPLES_DIR: Path = (
    REPO_ROOT / "packages" / "telemetry_importer" / "examples"
)
RAW_EXAMPLES_DIR: Path = IMPORTER_EXAMPLES_DIR / "raw"
CONVERTED_EXAMPLES_DIR: Path = IMPORTER_EXAMPLES_DIR / "converted"
PRIMARY_DEMO_CSV: Path = DEMO_DIR / "pc2_demo_20261207.csv"
LEGACY_DEMO_PATH: Path = LEGACY_DEMO_CSV
KNP_HYBRID_V2_VERSION: str = "snn-m100-apr2022-hybrid-v2"

_PROBE_OVERRIDE_MAP: dict[str, str] = {
    "device_payload": "device_payload",
    "thresholds": "default_thresholds",
    "poll_payload": "poll_payload",
}
_SERIES_OPTION_KEYS: frozenset[str] = frozenset(
    {"start_iso", "throttle_cnt", "gpu_temp_c"}
)


def make_test_config(tmp_path: Path, **overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "uploads_dir": tmp_path / "uploads",
        "recordings_dir": tmp_path / "recordings",
        "logs_dir": tmp_path / "logs",
        "log_level": "WARNING",
        "knp_base_url": "http://knp.test",
        "knp_timeout_s": 1.0,
        "knp_retry_cooldown_s": 0.0,
    }
    defaults.update(overrides)
    return Config(**defaults)


@asynccontextmanager
async def open_async_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        yield client


@asynccontextmanager
async def open_test_app(
    tmp_path: Path,
    *,
    knp: FakeKnpService | None = None,
    probe_factory: Callable[..., Any] | None = None,
    **config_overrides: Any,
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """Spin up an isolated FastAPI app and AsyncClient backed by deterministic fakes."""
    knp_service = knp if knp is not None else FakeKnpService(online=False)
    resolved_probe = (
        probe_factory if probe_factory is not None else make_probe_class()
    )
    async with knp_service.make_client() as knp_client:
        app = create_app(
            config=make_test_config(tmp_path, **config_overrides),
            probe_factory=resolved_probe,
            knp_http_client=knp_client,
        )
        async with open_async_client(app) as client:
            yield app, client


async def wait_for_state(
    app: FastAPI,
    expected: str | set[str],
    *,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    targets = {expected} if isinstance(expected, str) else set(expected)
    broadcaster = app.state.stream_broadcaster
    manager = app.state.session_manager
    with broadcaster.subscription() as queue:
        snap = manager.snapshot().model_dump(mode="json")
        if snap["state"] in targets:
            return snap
        async with asyncio.timeout(timeout_s):
            while True:
                envelope = await queue.get()
                if (
                    envelope.type is StreamEventType.STATUS
                    and envelope.payload.get("state") in targets
                ):
                    return dict(envelope.payload)


async def collect_envelopes_until(
    queue: asyncio.Queue[StreamEnvelope],
    stop_predicate: Callable[[StreamEnvelope], bool],
    *,
    timeout_s: float = 12.0,
) -> list[StreamEnvelope]:
    collected: list[StreamEnvelope] = []
    async with asyncio.timeout(timeout_s):
        while True:
            envelope = await queue.get()
            collected.append(envelope)
            if stop_predicate(envelope):
                return collected


def parse_sse_frame(frame: str) -> tuple[str | None, dict[str, Any] | None]:
    event_name: str | None = None
    data_payload: dict[str, Any] | None = None
    for line in frame.splitlines():
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_payload = json.loads(line.removeprefix("data:").strip())
    return event_name, data_payload


class FakeProbe:
    """Configurable deterministic Linux sensor Probe double."""

    available: tuple[str, ...] = ("cpu_temp_c", "cpu_util_pct", "mem_used_pct")
    admin_rights: bool = False
    gpu_backend: str = "none"
    device_payload: dict[str, Any] = {
        "type": "ноутбук",
        "model": "Test Laptop",
        "cpu": "Test CPU",
        "gpu": None,
        "ram_gb": 16.0,
        "os": "Linux",
        "kernel": "6.12",
    }
    default_thresholds: dict[str, float | None] = {
        "cpu_warn_c": None,
        "cpu_crit_c": None,
        "gpu_warn_c": None,
        "gpu_crit_c": None,
        "gpu_power_limit_w": None,
    }
    poll_payload: dict[str, Any] = {
        "cpu_temp_c": 51.0,
        "cpu_util_pct": float("nan"),
        "mem_used_pct": 40.0,
    }

    def __init__(self, *, gpu_backend: str = "auto") -> None:
        self.requested_gpu_backend = gpu_backend
        self.thresholds = dict(self.default_thresholds)
        self.closed = False
        self.primed = False
        self.poll_count = 0

    def device(self, model: str | None = None) -> dict[str, Any]:
        payload = dict(self.device_payload)
        if model is not None:
            payload["model"] = model
        return payload

    def settle_gpu(
        self,
        clock: Any,
        stopped: Callable[[], bool],
        max_s: float = 8.0,
    ) -> None:
        del clock, stopped, max_s

    def prime(self) -> None:
        self.primed = True

    def poll(self) -> dict[str, Any]:
        self.poll_count += 1
        return dict(self.poll_payload)

    def close(self) -> None:
        self.closed = True


class NoCpuSensorProbe(FakeProbe):
    available = ("cpu_util_pct", "mem_used_pct")
    gpu_backend = "none"


def make_probe_class(
    *,
    available: tuple[str, ...] = ("cpu_temp_c", "cpu_util_pct", "mem_used_pct"),
    gpu_backend: str = "none",
    admin_rights: bool = False,
    **overrides: Any,
) -> type[FakeProbe]:
    unknown = set(overrides) - set(_PROBE_OVERRIDE_MAP)
    if unknown:
        raise TypeError(f"Unsupported probe overrides: {sorted(unknown)}")
    attrs: dict[str, Any] = {
        "available": available,
        "gpu_backend": gpu_backend,
        "admin_rights": admin_rights,
    }
    for key, value in overrides.items():
        if value is not None:
            attrs[_PROBE_OVERRIDE_MAP[key]] = dict(value)
    return type("ConfiguredFakeProbe", (FakeProbe,), attrs)


@dataclass
class FakeKnpService:
    """MockTransport-backed KNP Hybrid-v2 HTTP inference test double."""

    online: bool = True
    ready: bool = True
    model_version: str = KNP_HYBRID_V2_VERSION
    pred_offset_c: float = 0.5
    fixed_pred_c: float | None = None
    fail_predict_calls: set[int] = field(default_factory=set)
    conflict_predict_calls: set[int] = field(default_factory=set)
    malformed_predict_calls: set[int] = field(default_factory=set)
    malformed_health: bool = False
    health_calls: int = 0
    reset_calls: list[dict[str, Any]] = field(default_factory=list)
    predict_calls: list[dict[str, Any]] = field(default_factory=list)

    def make_client(self, base_url: str = "http://knp.test") -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(self.handle),
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return self._handle_health()
        if path == "/reset":
            return self._handle_reset(request)
        if path == "/predict":
            return self._handle_predict(request)
        return httpx.Response(404, json={"detail": "not found"})

    def _handle_health(self) -> httpx.Response:
        self.health_calls += 1
        if not self.online:
            raise httpx.ConnectError("KNP server unreachable")
        if self.malformed_health:
            return httpx.Response(
                200,
                json={"ready": True, "status": "ok", "model_version": []},
            )
        return httpx.Response(
            200,
            json={
                "status": "ok" if self.ready else "degraded",
                "model_name": "knp_snn",
                "model_version": self.model_version,
                "ready": self.ready,
            },
        )

    def _handle_reset(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.reset_calls.append(body)
        if not self.online:
            raise httpx.ConnectError("KNP server unreachable")
        return httpx.Response(
            200,
            json={"status": "ok", "device_id": body["device_id"]},
        )

    def _handle_predict(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.predict_calls.append(body)
        call_num = len(self.predict_calls)

        if not self.online:
            raise httpx.ConnectError("KNP server unreachable")
        if call_num in self.fail_predict_calls:
            return httpx.Response(503, json={"detail": "inference unavailable"})
        if call_num in self.conflict_predict_calls:
            return httpx.Response(
                409,
                json={"detail": "Timestamp must advance, or reset the device history"},
            )
        if call_num in self.malformed_predict_calls:
            return httpx.Response(200, json={"target_timestamp": "bad"})

        return self._build_prediction_response(body)

    def _build_prediction_response(self, body: dict[str, Any]) -> httpx.Response:
        ts_dt = parse_utc_iso(body["timestamp"])
        target_iso = format_utc_iso(ts_dt + timedelta(minutes=1))
        cpu_temp = body["features"]["cpu_temp_c"]
        if cpu_temp is None:
            return httpx.Response(422, json={"detail": "cpu_temp_c is required"})
        pred_cpu = (
            self.fixed_pred_c
            if self.fixed_pred_c is not None
            else round(float(cpu_temp) + self.pred_offset_c, 4)
        )
        return httpx.Response(
            200,
            json={
                "device_id": body["device_id"],
                "timestamp": body["timestamp"],
                "target_timestamp": target_iso,
                "pred_cpu_temp_c": pred_cpu,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": self.model_version,
                "inference_ms": 1.8,
            },
        )


def build_unified_csv(rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(uf.FIELDS))
    writer.writeheader()
    for row in rows:
        full_row = {field: "" for field in uf.FIELDS}
        for key, value in row.items():
            full_row[key] = "" if value is None else str(value)
        writer.writerow(full_row)
    return buffer.getvalue().encode("utf-8")


def build_minute_series_csv(
    temps_c: Sequence[float],
    *,
    device_id: str = "pc2",
    stage: str = "idle",
    step_s: int = 60,
    **options: Any,
) -> bytes:
    unknown = set(options) - _SERIES_OPTION_KEYS
    if unknown:
        raise TypeError(f"Unsupported series options: {sorted(unknown)}")
    start_iso = str(options.get("start_iso", "2026-12-07T10:00:00Z"))
    throttle_cnt = int(options.get("throttle_cnt", 0))
    gpu_temp_c = options.get("gpu_temp_c")

    start_dt = parse_utc_iso(start_iso)
    rows: list[dict[str, Any]] = []
    for idx, temp in enumerate(temps_c):
        ts = format_utc_iso(start_dt + timedelta(seconds=idx * step_s))
        rows.append(
            {
                "timestamp": ts,
                "device_id": device_id,
                "source": "pc",
                "stage": stage,
                "cpu_temp_c": temp,
                "cpu_temp_max_c": round(temp + 2.0, 2),
                "cpu_util_pct": 12.0,
                "mem_used_pct": 42.0,
                "gpu_temp_c": gpu_temp_c,
                "cpu_freq_mhz": 2200,
                "cpu_throttle_cnt": throttle_cnt,
            }
        )
    return build_unified_csv(rows)


def make_minute_out(timestamp: str, **overrides: Any) -> TelemetryMinuteOut:
    filled_fields = list(overrides.pop("filled_fields", ()))
    defaults: dict[str, Any] = {
        "timestamp": timestamp,
        "device_id": "pc2",
        "source": "pc",
        "stage": "idle",
        "cpu_temp_c": 55.0,
        "cpu_util_pct": 15.0,
        "mem_used_pct": 45.0,
        "cpu_throttle_cnt": 0,
        "sample_count": 60,
        "is_filled": "cpu_temp_c" in filled_fields,
        "filled_fields": filled_fields,
    }
    defaults.update(overrides)
    return TelemetryMinuteOut(**defaults)


def make_forecast_out(
    timestamp: str,
    *,
    pred_cpu_temp_c: float | None = 55.0,
    pred_gpu_temp_c: float | None = None,
    model_name: str = "knp_snn",
    model_version: str | None = KNP_HYBRID_V2_VERSION,
) -> ForecastOut:
    target = format_utc_iso(parse_utc_iso(timestamp) + timedelta(minutes=1))
    return ForecastOut(
        timestamp=timestamp,
        target_timestamp=target,
        pred_cpu_temp_c=pred_cpu_temp_c,
        pred_gpu_temp_c=pred_gpu_temp_c,
        model_name=model_name,
        model_version=model_version,
        inference_ms=1.5,
        is_fallback=False,
    )


__all__ = [
    "API_PREFIX",
    "CONVERTED_EXAMPLES_DIR",
    "IMPORTER_EXAMPLES_DIR",
    "KNP_HYBRID_V2_VERSION",
    "LEGACY_DEMO_PATH",
    "PRIMARY_DEMO_CSV",
    "RAW_EXAMPLES_DIR",
    "FakeKnpService",
    "FakeProbe",
    "NoCpuSensorProbe",
    "build_minute_series_csv",
    "build_unified_csv",
    "collect_envelopes_until",
    "make_forecast_out",
    "make_minute_out",
    "make_probe_class",
    "make_test_config",
    "open_async_client",
    "open_test_app",
    "parse_sse_frame",
    "wait_for_state",
]
