import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager, suppress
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
from .overheat_detector import default_detector_factory
from .predictor_service import ExternalModel
from .sources.base import TelemetrySource
from .sources.csv_replay_source import CsvReplaySource, read_ticks
from .sources.imported_log_source import ImportedLogSource
from .sources.live_linux_source import LiveLinuxSource
from .stream_broadcaster import StreamBroadcaster


class SessionManager:
    def __init__(
        self,
        catalog,
        client,
        probe_factory=Probe,
        detector_factory=default_detector_factory,
    ):
        self.catalog = catalog
        self.client = client
        self.probe_factory = probe_factory
        self.detector_factory = detector_factory
        self.lock = asyncio.Lock()
        self.probe_lock = asyncio.Lock()
        self.host_info = None
        self.stream = StreamBroadcaster()
        self.task = None
        self.starting = False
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
        self._forecast_device_id = None
        self._manual_deviation_cpu = False
        self._manual_t_base_cpu = False
        self._manual_t_base_gpu = False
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
        result = dict(
            status="not_started",
            pairs_collected=0,
            min_pairs_required=5,
            mean_error_cpu_c=None,
            sigma_cpu_c=None,
            deviation_cpu_c=None,
            **{k: self.thresholds.get(k) for k in ("t_base_cpu_c", "t_base_gpu_c")},
        )
        if self.detector and hasattr(self.detector, "calibration"):
            cal = self.detector.calibration(
                self.device["device_id"], thresholds=self.thresholds
            )
            for key, value in cal.items():
                if key in ("t_base_cpu_c", "t_base_gpu_c") and value is None:
                    continue
                result[key] = value
        return result

    def sync_calibration_thresholds(self):
        cal = self.calibration()
        if not self._manual_deviation_cpu:
            fc = self.telemetry.forecast
            if (
                fc is not None
                and self.detector
                and hasattr(self.detector, "forecast_deviation")
            ):
                dev_id = self._forecast_device_id or self.device["device_id"]
                val = self.detector.forecast_deviation(
                    dev_id, {**fc, "device_id": dev_id}, thresholds=self.thresholds
                )
            else:
                val = cal.get("deviation_cpu_c")
            self.thresholds["deviation_cpu_c"] = (
                float(val) if (val is not None and float(val) >= 0) else None
            )
        return cal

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
        if self.starting or self.state in ("running", "paused"):
            raise AppError(409, "Сессия уже активна")

    @asynccontextmanager
    async def _reserve_start(self):
        async with self.lock:
            self.available()
            self.starting = True
        try:
            yield
        finally:
            async with self.lock:
                self.starting = False

    async def start(self, options):
        async with self._reserve_start():
            recording = (
                None
                if isinstance(options, Live)
                else await asyncio.to_thread(self.catalog.validated, options.file_id)
            )
            return await self._start_reserved(options, recording)

    async def _calibrate_detector(self, calib_path, dev, processor, options, thresholds):
        detector = self.detector_factory() if self.detector_factory else None
        model = ExternalModel(self.client, options.model)
        if detector is None or not hasattr(detector, "calibrate_step"):
            return detector, model
        calib_proc = MinuteFeatureProcessor(
            ProcessorConfig(enable_online_baseline_fallback=False)
        )
        base = processor.get_baseline(dev)
        if base is not None and (
            base.cpu_temp_base_c is not None or base.gpu_temp_base_c is not None
        ):
            calib_proc.set_baseline(dev, base)
        ticks = await asyncio.to_thread(lambda: list(read_ticks(calib_path)))
        records = list(calib_proc.push_many(ticks)) + calib_proc.flush()
        calib_thresholds = dict(thresholds)
        if base is not None:
            calib_thresholds["t_base_cpu_c"] = base.cpu_temp_base_c
            calib_thresholds["t_base_gpu_c"] = base.gpu_temp_base_c
        previous = None
        previous_device = None
        for minute in records:
            if previous and (
                previous["target_timestamp"] != minute.timestamp
                or previous_device != minute.device_id
                or minute.history_reset
            ):
                previous = None
            forecast = await model.predict(minute)
            prev_arg = (
                {**previous, "device_id": previous_device}
                if previous is not None
                else None
            )
            forecast_arg = {**forecast, "device_id": minute.device_id}
            detector.calibrate_step(
                minute.to_dict(), prev_arg, forecast_arg, calib_thresholds
            )
            previous = forecast
            previous_device = minute.device_id
        if hasattr(detector, "reset_runtime"):
            detector.reset_runtime(dev)
        if model.selection != "persistence":
            with suppress(httpx.HTTPError, ValueError):
                await model.reset(dev)
        return detector, model

    async def start_recording(self, options, recording, publish_upload=None):
        async with self._reserve_start():
            return await self._start_reserved(options, recording, publish_upload)

    async def _start_reserved(self, options, recording, publish_upload=None):
        live = isinstance(options, Live)
        dev = options.device_id if live else recording.device["device_id"]
        processor, calib = await prepare_processor(
            self.catalog, options, dev, replay_recording=recording
        )
        precalibrated = None
        if calib is not None:
            base_thresholds = (
                dict(recording.thresholds)
                if recording
                else dict(self.hardware_thresholds)
            )
            precalibrated = await self._calibrate_detector(
                calib.path, dev, processor, options, base_thresholds
            )
        async with self.lock:
            if self.state in ("running", "paused"):
                raise AppError(409, "Сессия уже активна")
            if self.task:
                await self.task
            if publish_upload is not None:
                publish_upload()
            self.clear()
            self.processor = processor
            if precalibrated is not None:
                self.detector, self.model = precalibrated
            else:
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
                self._manual_deviation_cpu = (
                    recording.thresholds.get("deviation_cpu_c") is not None
                )
                self.device = recording.device.copy()
                self.speed = options.speed
            else:
                self.device["device_id"] = dev
            self.update_baseline()
            self.sync_calibration_thresholds()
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
            if self.starting:
                raise AppError(409, "Команда недоступна во время запуска сессии")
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
                previous["target_timestamp"] != minute.timestamp
                or self._forecast_device_id != minute.device_id
                or minute.history_reset
            ):
                previous = None
            forecast = await self.model.predict(minute)
            if not await self.ready():
                return
            if not self._manual_t_base_cpu and minute.cpu_temp_base_c is not None:
                self.thresholds["t_base_cpu_c"] = minute.cpu_temp_base_c
            if not self._manual_t_base_gpu and minute.gpu_temp_base_c is not None:
                self.thresholds["t_base_gpu_c"] = minute.gpu_temp_base_c
            if (
                minute.history_reset
                and self.detector
                and hasattr(self.detector, "on_history_reset")
            ):
                self.detector.on_history_reset(minute.device_id)
            point = minute.to_dict()
            prev_arg = (
                {**previous, "device_id": self._forecast_device_id}
                if previous is not None
                else None
            )
            forecast_arg = {**forecast, "device_id": minute.device_id}
            eval_thresholds = dict(self.thresholds)
            if not self._manual_deviation_cpu:
                eval_thresholds["deviation_cpu_c"] = None
            health, events = (
                self.detector.evaluate(point, prev_arg, forecast_arg, eval_thresholds)
                if self.detector
                else (unknown(minute.timestamp), [])
            )
            if self.detector and hasattr(self.detector, "forecast_deviation"):
                fc_dev = self.detector.forecast_deviation(
                    minute.device_id, forecast_arg, thresholds=self.thresholds
                )
                if (
                    self._manual_deviation_cpu
                    and not forecast.get("is_fallback")
                    and fc_dev is not None
                ):
                    effective_dev = self.thresholds.get("deviation_cpu_c")
                else:
                    effective_dev = fc_dev
            else:
                cal_fallback = self.calibration()
                effective_dev = (
                    self.thresholds.get("deviation_cpu_c")
                    if self._manual_deviation_cpu
                    else cal_fallback.get("deviation_cpu_c")
                )
            if not self._manual_deviation_cpu:
                self.thresholds["deviation_cpu_c"] = (
                    float(effective_dev)
                    if (effective_dev is not None and float(effective_dev) >= 0)
                    else None
                )
            cal = self.calibration()
            if (
                forecast.get("pred_cpu_temp_c") is not None
                and effective_dev is not None
                and effective_dev >= 0
            ):
                forecast["lower_bound_c"] = forecast["pred_cpu_temp_c"] - effective_dev
                forecast["upper_bound_c"] = forecast["pred_cpu_temp_c"] + effective_dev
            self.health, self.telemetry.forecast = health, forecast
            self._forecast_device_id = minute.device_id
            for chip in ("cpu", "gpu"):
                point["predicted_" + chip + "_temp_c"] = (previous or {}).get(
                    "pred_" + chip + "_temp_c"
                )
            pred = point["predicted_cpu_temp_c"]
            point["residual_cpu_c"] = (
                minute.cpu_temp_c - pred
                if pred is not None
                and minute.cpu_temp_c is not None
                and not minute.is_filled
                and "cpu_temp_c" not in minute.filled_fields
                else None
            )
            point.update(health_status=health["status"], reasons=health["reasons"])
            self.telemetry.add_minute(point)
            self.stream.publish(
                "minute",
                {
                    "point": point,
                    "forecast": forecast,
                    "health": health,
                    "calibration": cal,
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
