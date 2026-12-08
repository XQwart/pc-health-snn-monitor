import asyncio
import logging
import threading
import time
from contextlib import suppress
from uuid import uuid4

import httpx
from linux_sensors import Probe
from realtime_features import DeviceBaseline, MinuteFeatureProcessor, ProcessorConfig

from ..exceptions.base_exceptions import AppError
from ..repositories.event_repository import EventRepository
from ..repositories.telemetry_repository import TelemetryRepository
from ..schemas.health_schemas import Device
from ..schemas.session_schemas import Live
from ..schemas.stream_events import now
from ..schemas.threshold_schemas import ThresholdPatch
from .alert_service import unknown
from .feature_pipeline_service import prepare_processor
from .predictor_service import ExternalModel
from .sources.base import TelemetrySource
from .sources.csv_replay_source import CsvReplaySource
from .sources.imported_log_source import ImportedLogSource
from .sources.live_linux_source import LiveLinuxSource
from .stream_broadcaster import StreamBroadcaster


class SessionManager:
    def __init__(self, catalog, client, probe_factory=Probe, detector_factory=None):
        self.catalog = catalog
        self.client = client
        self.probe_factory = probe_factory
        self.detector_factory = detector_factory
        self.lock = asyncio.Lock()
        self.probe_lock = asyncio.Lock()
        self.host_info = None
        self.stream = StreamBroadcaster()
        self.task = None
        self.clear()

    def clear(self):
        self.device = Device(device_id="pc1").model_dump()
        self.hardware_thresholds = ThresholdPatch().model_dump()
        self.thresholds = dict(self.hardware_thresholds)
        self.fields = []
        self.state = "idle"
        self.mode = self.id = self.recording = self.error = None
        if hasattr(self, "telemetry"):
            self.telemetry.close()
        self.telemetry = TelemetryRepository()
        self.events = EventRepository()
        self.fallback_incident = None
        self.health = unknown(now())
        self.model = ExternalModel(self.client, "auto")
        self.processor = MinuteFeatureProcessor(
            ProcessorConfig(enable_online_baseline_fallback=True)
        )
        self.clock_generation = 0
        self.speed = 1
        self.row = 0
        self.elapsed = 0
        self.started = None
        self.stop_flag = threading.Event()
        self.wake = asyncio.Event()
        self.detector = self.detector_factory() if self.detector_factory else None
        self.use_host_info()

    def use_host_info(self):
        if self.host_info:
            device, fields, thresholds = self.host_info
            self.device = dict(device)
            self.fields = list(fields)
            self.hardware_thresholds.update(thresholds)
            self.thresholds.update(thresholds)

    def progress(self):
        total = self.recording.info["rows"] if self.recording else None
        elapsed = self.elapsed + (
            time.monotonic() - self.started if self.started is not None else 0
        )
        return {
            "total_rows": total,
            "current_row": self.row,
            "elapsed_s": round(elapsed, 3),
            "percent": round(100 * self.row / total, 2) if total else None,
        }

    def calibration(self):
        return dict(
            status="not_started",
            pairs_collected=0,
            min_pairs_required=5,
            sigma_cpu_c=None,
            deviation_cpu_c=None,
            **{k: self.thresholds.get(k) for k in ("t_base_cpu_c", "t_base_gpu_c")},
        )

    def snapshot(self):
        info = self.recording.info if self.recording else {}
        return {
            "session_id": self.id,
            "state": self.state,
            "mode": self.mode,
            "device": self.device,
            "filename": info.get("filename"),
            "file_id": info.get("file_id"),
            "speed": self.speed,
            "progress": self.progress(),
            "health": self.health,
            "thresholds": dict(self.thresholds),
            "calibration": self.calibration(),
            "latest_tick": self.telemetry.ticks[-1] if self.telemetry.ticks else None,
            "latest_minute": self.telemetry.minutes[-1]
            if self.telemetry.minutes
            else None,
            "forecast": self.telemetry.forecast,
            "active_model": (self.telemetry.forecast or {}).get(
                "model_name", "persistence"
            ),
            "model_version": (self.telemetry.forecast or {}).get(
                "model_version", "1.0"
            ),
            "knp_connected": self.model.connected,
            "error_message": self.error,
        }

    def transition(self, state):
        if self.started is not None:
            self.elapsed += time.monotonic() - self.started
        self.started = time.monotonic() if state == "running" else None
        self.clock_generation += 1
        self.state = state
        self.wake.set()
        result = self.snapshot()
        self.stream.publish("status", result)
        return result

    def available(self):
        if self.state in ("running", "paused"):
            raise AppError(409, "Сессия уже активна")

    async def start(self, options):
        self.available()
        recording = (
            None
            if isinstance(options, Live)
            else await asyncio.to_thread(self.catalog.validated, options.file_id)
        )
        return await self.start_recording(options, recording)

    async def start_recording(self, options, recording, publish_upload=None):
        live = isinstance(options, Live)
        dev = options.device_id if live else recording.device["device_id"]
        processor = await prepare_processor(self.catalog, options, dev)
        async with self.lock:
            self.available()
            if self.task:
                await self.task
            if publish_upload is not None:
                publish_upload()
            self.clear()
            self.processor = processor
            self.model = ExternalModel(self.client, options.model)
            self.id = "sess_" + uuid4().hex
            self.recording = recording
            source: TelemetrySource
            if live:
                source = LiveLinuxSource()
            elif options.file_id.startswith("upl_"):
                source = ImportedLogSource()
            else:
                source = CsvReplaySource()
            self.mode = source.mode
            if recording:
                self.fields = recording.fields
                self.hardware_thresholds = dict(recording.thresholds)
                self.thresholds = dict(recording.thresholds)
                self.device = recording.device.copy()
                self.speed = options.speed
            else:
                self.device["device_id"] = dev
            self.update_baseline()
            state = self.transition("running")
            self.stream.publish(
                "snapshot", {"session": state, "history": [], "events": []}
            )
            self.task = asyncio.create_task(self.run(source, options))
            return state

    def update_baseline(self):
        base = self.processor.get_baseline(self.device["device_id"]) or DeviceBaseline()
        self.thresholds.update(
            t_base_cpu_c=base.cpu_temp_base_c, t_base_gpu_c=base.gpu_temp_base_c
        )

    async def control(self, action, speed=None):
        async with self.lock:
            if action in ("stop", "reset"):
                self.stop_flag.set()
                self.wake.set()
                if self.task:
                    await self.task
                    self.task = None
                if action == "reset":
                    if self.id and self.model.selection != "persistence":
                        with suppress(httpx.HTTPError, ValueError):
                            await self.model.reset(self.device["device_id"])
                    self.clear()
                    self.stream.publish(
                        "snapshot",
                        {"session": self.snapshot(), "history": [], "events": []},
                    )
                return self.transition("idle")
            if (
                action == "speed"
                and self.mode in ("replay", "uploaded")
                and self.state in ("paused", "running")
            ):
                self.speed = speed
                return self.transition(self.state)
            if action == "pause" and self.state == "running":
                return self.transition("paused")
            if action == "resume" and self.state == "paused":
                return self.transition("running")
            raise AppError(409, "Команда недоступна в текущем состоянии")

    async def ready(self):
        while self.state == "paused" and not self.stop_flag.is_set():
            self.wake.clear()
            await self.wake.wait()
        return not self.stop_flag.is_set()

    async def delay(self, seconds):
        self.wake.clear()
        if not self.stop_flag.is_set():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.wake.wait(), seconds)

    def tick(self, row, pending):
        self.row += 1
        self.telemetry.ticks.append(row)
        self.stream.publish("tick", {"tick": row, "progress": self.progress()})
        for minute in self.processor.push(row):
            pending.put_nowait(minute)

    def system_event(self, minute, code, title, status):
        return {
            "id": "evt_" + uuid4().hex,
            "device_id": minute.device_id,
            "code": code,
            "title": title,
            "message": title,
            "severity": "info",
            "status": status,
            "started_at": minute.timestamp,
            "updated_at": minute.timestamp,
            "ended_at": minute.timestamp if status == "resolved" else None,
            "metrics_snapshot": {},
        }

    async def consume(self, pending):
        while (minute := await pending.get()) is not None:
            previous = self.telemetry.forecast
            if previous and (
                previous["target_timestamp"] != minute.timestamp or minute.history_reset
            ):
                previous = None
            forecast = await self.model.predict(minute)
            if not await self.ready():
                return
            if minute.history_reset and self.detector_factory:
                self.detector = self.detector_factory()
            point = minute.to_dict()
            health, events = (
                self.detector.evaluate(point, previous, forecast, dict(self.thresholds))
                if self.detector
                else (unknown(minute.timestamp), [])
            )
            self.health, self.telemetry.forecast = health, forecast
            for chip in ("cpu", "gpu"):
                point["predicted_" + chip + "_temp_c"] = (previous or {}).get(
                    "pred_" + chip + "_temp_c"
                )
            pred = point["predicted_cpu_temp_c"]
            point["residual_cpu_c"] = (
                minute.cpu_temp_c - pred
                if pred is not None
                and minute.cpu_temp_c is not None
                and "cpu_temp_c" not in minute.filled_fields
                else None
            )
            point.update(health_status=health["status"], reasons=health["reasons"])
            self.telemetry.add_minute(point)
            self.update_baseline()
            self.stream.publish(
                "minute",
                {
                    "point": point,
                    "forecast": forecast,
                    "health": health,
                    "calibration": self.calibration(),
                },
            )
            changes = list(events)
            if forecast["is_fallback"] and self.fallback_incident is None:
                self.fallback_incident = self.system_event(
                    minute,
                    "knp_fallback",
                    "KNP недоступен. Включён persistence.",
                    "active",
                )
                changes.append(self.fallback_incident)
                self.stream.publish(
                    "error",
                    {
                        "code": "KNP_UNAVAILABLE",
                        "detail": self.fallback_incident["title"],
                        "recoverable": True,
                    },
                )
            elif self.fallback_incident and not forecast["is_fallback"]:
                changes.append(
                    dict(
                        self.fallback_incident,
                        status="resolved",
                        updated_at=minute.timestamp,
                        ended_at=minute.timestamp,
                    )
                )
                self.fallback_incident = None
            if minute.history_reset:
                changes.append(
                    self.system_event(
                        minute,
                        "history_reset",
                        minute.reset_reason or "Сброс истории",
                        "resolved",
                    )
                )
            for event in changes:
                self.events.upsert(event)
                self.stream.publish("event", event)

    async def run(self, source, options):
        pending = asyncio.Queue()
        consumer = asyncio.create_task(self.consume(pending))
        try:

            async def produce():
                await source.run(self, options, pending)
                if not self.stop_flag.is_set():
                    for minute in self.processor.flush():
                        pending.put_nowait(minute)
                pending.put_nowait(None)

            producer = asyncio.create_task(produce())
            await asyncio.gather(producer, consumer)
            if not self.stop_flag.is_set():
                self.transition("completed")
        except Exception as exc:
            logging.getLogger("pc_health.session").exception(
                "Session %s failed", self.id
            )
            self.stop_flag.set()
            self.wake.set()
            self.error = str(exc)
            self.stream.publish(
                "error",
                {"code": "SOURCE_ERROR", "detail": self.error, "recoverable": False},
            )
            self.transition("error")
        finally:
            consumer.cancel()
            await asyncio.gather(producer, consumer, return_exceptions=True)
