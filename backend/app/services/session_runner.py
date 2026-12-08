from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from ..core.time_utils import is_consecutive_minute
from ..repositories.event_repository import EventRecordInput
from ..schemas.common_schemas import ModelIdEnum, ModelSelection
from ..schemas.event_schemas import AlertCode, AlertEventOut, EventSeverityEnum
from ..schemas.session_schemas import SessionStateEnum
from ..schemas.stream_events import (
    ErrorStreamPayload,
    MinutePayload,
    StreamEventType,
    TickPayload,
)
from ..schemas.telemetry_schemas import ForecastOut
from .feature_pipeline_service import (
    FeaturePipelineService,
    MinuteContext,
    MinuteRecord,
)
from .predictor_service import PredictOutcome, with_forecast_bounds
from .session_state import SessionDependencies, SessionRuntime
from .sources.base import SourceSample, TelemetrySource

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _MinuteInputs:
    previous_forecast: ForecastOut | None
    requested_model: ModelSelection
    deviation_cpu_c: float | None


class SessionRunner:
    """Executes background sample consumption, minute inference, and broadcasts."""

    _deps: SessionDependencies
    _runtime: SessionRuntime

    def __init__(
        self,
        deps: SessionDependencies,
        runtime: SessionRuntime,
    ) -> None:
        self._deps = deps
        self._runtime = runtime

    async def run_session(self, run_id: str, source: TelemetrySource) -> None:
        try:
            async for sample in source.iter_samples():
                if not self._runtime.is_active_run(run_id):
                    return
                await self._handle_sample(run_id, sample)
            await self._finalize_completed_run(run_id, source)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Session %s failed", run_id)
            await self._finalize_failed_run(run_id, source, str(exc))
        finally:
            if not self._runtime.stop_requested:
                await source.close()

    async def on_live_clock_tick(self, now_iso: str) -> None:
        async with self._runtime.state_lock:
            if (
                self._runtime.state is not SessionStateEnum.RUNNING
                or self._runtime.session_id is None
            ):
                return
            run_id = self._runtime.session_id
            records = self._deps.feature_pipeline.advance_clock(
                now_iso, device_id=self._runtime.device.device_id
            )
        for record in records:
            await self._process_closed_minute(run_id, record)

    async def _finalize_completed_run(
        self,
        run_id: str,
        source: TelemetrySource,
    ) -> None:
        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            flushed = self._deps.feature_pipeline.flush(
                device_id=self._runtime.device.device_id
            )

        for record in flushed:
            await self._process_closed_minute(run_id, record)

        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            self._runtime.last_progress = source.progress()
            self._runtime.state = SessionStateEnum.COMPLETED
            self._runtime.source = None
            snap = self._runtime.snapshot_unlocked(self._deps)
        self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)

    async def _finalize_failed_run(
        self,
        run_id: str,
        source: TelemetrySource,
        detail: str,
    ) -> None:
        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            self._runtime.last_progress = source.progress()
            self._runtime.state = SessionStateEnum.ERROR
            self._runtime.error_message = detail
            self._runtime.source = None
            snap = self._runtime.snapshot_unlocked(self._deps)
        self._deps.broadcaster.broadcast(
            StreamEventType.ERROR,
            ErrorStreamPayload(
                code=AlertCode.SOURCE_ERROR.value,
                detail=detail,
                recoverable=False,
            ),
        )
        self._deps.broadcaster.broadcast(StreamEventType.STATUS, snap)

    async def _handle_sample(self, run_id: str, sample: SourceSample) -> None:
        if sample.looped:
            await self._handle_loop_boundary(run_id)

        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            tick = self._deps.telemetry_repo.add_tick(sample.row)
            source = self._runtime.source
            progress = source.progress() if source is not None else None
            self._runtime.last_progress = progress
            closed_records = self._deps.feature_pipeline.push_sample(sample.row)

        self._deps.broadcaster.broadcast(
            StreamEventType.TICK,
            TickPayload(tick=tick, progress=progress),
            timestamp=tick.timestamp,
        )
        for record in closed_records:
            await self._process_closed_minute(run_id, record)

    async def _handle_loop_boundary(self, run_id: str) -> None:
        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            flushed = self._deps.feature_pipeline.flush(
                device_id=self._runtime.device.device_id
            )
        for record in flushed:
            await self._process_closed_minute(run_id, record)

        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            device_id = self._runtime.device.device_id
            notify_remote = (
                self._runtime.requested_model != ModelIdEnum.PERSISTENCE.value
                and self._deps.predictor.is_knp_connected()
            )
            self._deps.feature_pipeline.reset_device(
                device_id, keep_baseline=True, reason="loop"
            )
            self._deps.alert_service.reset_continuity()
            self._runtime.pending_forecast = None
            self._runtime.pending_forecast_ts = None
            self._runtime.pending_forecast_device_id = None

        await self._deps.predictor.reset_device(device_id, notify_remote=notify_remote)

    async def _process_closed_minute(
        self,
        run_id: str,
        record: MinuteRecord,
    ) -> None:
        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            inputs = self._match_previous_forecast_unlocked(record)

        outcome = await self._deps.predictor.predict(
            record,
            requested_model=inputs.requested_model,
            deviation_cpu_c=inputs.deviation_cpu_c,
        )

        async with self._runtime.state_lock:
            if not self._runtime.is_active_run(run_id):
                return
            prev_fc = inputs.previous_forecast
            draft_minute = FeaturePipelineService.record_to_minute_out(
                record,
                MinuteContext(
                    active_model=outcome.forecast.model_name,
                    predicted_cpu_temp_c=prev_fc.pred_cpu_temp_c if prev_fc else None,
                    predicted_gpu_temp_c=prev_fc.pred_gpu_temp_c if prev_fc else None,
                ),
            )
            fallback_events = self._record_fallback_transition_unlocked(record, outcome)
            eval_result = self._deps.alert_service.evaluate(
                draft_minute,
                outcome.forecast,
                self._runtime.thresholds,
                previous_forecast=prev_fc,
                use_minute_baselines=True,
            )
            forecast = with_forecast_bounds(
                outcome.forecast,
                eval_result.forecast_deviation_cpu_c,
            )
            finalized = draft_minute.model_copy(
                update={
                    "health_status": eval_result.health.status,
                    "reasons": list(eval_result.health.reasons),
                }
            )
            self._deps.telemetry_repo.add_minute(finalized)
            self._deps.telemetry_repo.set_forecast(forecast)
            self._runtime.health = eval_result.health
            self._runtime.pending_forecast = forecast
            self._runtime.pending_forecast_ts = record.timestamp
            self._runtime.pending_forecast_device_id = record.device_id
            status_snapshot = (
                self._runtime.snapshot_unlocked(self._deps)
                if (outcome.fallback_entered or outcome.fallback_recovered)
                else None
            )

        self._deps.broadcaster.broadcast(
            StreamEventType.MINUTE,
            MinutePayload(
                point=finalized,
                forecast=forecast,
                health=eval_result.health,
                calibration=eval_result.calibration,
            ),
            timestamp=finalized.timestamp,
        )
        for event in (*fallback_events, *eval_result.emitted_events):
            self._deps.broadcaster.broadcast(
                StreamEventType.EVENT,
                event,
                timestamp=event.updated_at,
            )
        if status_snapshot is not None:
            self._deps.broadcaster.broadcast(StreamEventType.STATUS, status_snapshot)

    def _match_previous_forecast_unlocked(self, record: MinuteRecord) -> _MinuteInputs:
        prev = self._runtime.pending_forecast
        matched = (
            prev is not None
            and not record.history_reset
            and prev.target_timestamp == record.timestamp
            and self._runtime.pending_forecast_device_id == record.device_id
            and is_consecutive_minute(
                self._runtime.pending_forecast_ts, record.timestamp
            )
        )
        return _MinuteInputs(
            previous_forecast=prev if matched else None,
            requested_model=self._runtime.requested_model,
            deviation_cpu_c=self._deps.alert_service.effective_deviation_cpu_c(
                self._runtime.thresholds
            ),
        )

    def _record_fallback_transition_unlocked(
        self,
        record: MinuteRecord,
        outcome: PredictOutcome,
    ) -> list[AlertEventOut]:
        if outcome.fallback_entered:
            detail = outcome.error_detail or "Сервис KNP недоступен."
            event, changed = self._deps.event_repo.upsert_active(
                EventRecordInput(
                    device_id=record.device_id,
                    code=AlertCode.KNP_FALLBACK.value,
                    severity=EventSeverityEnum.INFO,
                    title="KNP недоступен: используется persistence",
                    message=(
                        f"Переключение на локальный прогноз persistence ({detail})."
                    ),
                    timestamp=record.timestamp,
                    metrics_snapshot={
                        "active_model": ModelIdEnum.PERSISTENCE.value,
                        "error": detail,
                    },
                )
            )
            return [event] if changed else []
        if not outcome.fallback_recovered:
            return []
        resolved = self._deps.event_repo.resolve_active(
            device_id=record.device_id,
            code=AlertCode.KNP_FALLBACK.value,
            timestamp=record.timestamp,
            metrics_snapshot={"active_model": ModelIdEnum.KNP_SNN.value},
        )
        if resolved is not None:
            return [resolved]
        return [
            self._deps.event_repo.record_oneshot(
                EventRecordInput(
                    device_id=record.device_id,
                    code=AlertCode.KNP_RECOVERED.value,
                    severity=EventSeverityEnum.INFO,
                    title="Соединение с KNP восстановлено",
                    message="Прогнозирование возвращено на модель KNP SNN.",
                    timestamp=record.timestamp,
                    metrics_snapshot={"active_model": ModelIdEnum.KNP_SNN.value},
                )
            )
        ]
