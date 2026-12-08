from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass

from ..core.constants import DEFAULT_DEVICE_ID, SCHEMA_VERSION
from ..core.numeric import sanitize_finite
from ..core.time_utils import parse_utc_iso, utc_now_iso
from ..exceptions.base_exceptions import BadRequestError
from ..repositories.event_repository import EventRepository
from ..repositories.telemetry_repository import TelemetryRepository
from ..schemas.common_schemas import ReportFormat
from ..schemas.event_schemas import AlertEventOut, EventSeverityEnum
from ..schemas.report_schemas import ReportOut, ReportSessionOut, ReportSummaryOut
from ..schemas.session_schemas import SessionStateOut
from ..schemas.telemetry_schemas import TelemetryMinuteOut

_JSON_MEDIA_TYPE: str = "application/json; charset=utf-8"
_CSV_MEDIA_TYPE: str = "text/csv; charset=utf-8"
_REPORT_FILENAME_PREFIX: str = "pc-health-report"
_REPORT_TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"
_SAFE_SLUG_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_-]+")

_EVENT_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "device_id",
    "severity",
    "status",
    "code",
    "title",
    "message",
    "started_at",
    "updated_at",
    "ended_at",
    "metrics_snapshot",
)
_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "minutes_total",
    "events_total",
    "warning_events",
    "critical_events",
    "assessment_status",
    "max_cpu_temp_c",
    "max_cpu_temp_max_c",
    "max_gpu_temp_c",
    "throttle_minutes_count",
)


@dataclass(frozen=True, slots=True)
class ReportExportPayload:
    media_type: str
    headers: dict[str, str]
    content: bytes | None = None
    stream: Iterator[bytes] | None = None


def _build_attachment_headers(
    device_id: str,
    generated_at: str,
    extension: str,
) -> dict[str, str]:
    safe_device = _SAFE_SLUG_RE.sub("_", device_id).strip("_") or DEFAULT_DEVICE_ID
    ts_slug = parse_utc_iso(generated_at).strftime(_REPORT_TIMESTAMP_FORMAT)
    filename = f"{_REPORT_FILENAME_PREFIX}-{safe_device}-{ts_slug}.{extension}"
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


def _stream_report_json(
    report: ReportOut,
    minutes_iter: Iterator[str],
) -> Iterator[bytes]:
    header_fields = sanitize_finite(
        report.model_dump(mode="json", exclude={"telemetry_minutes"})
    )
    serialized_pairs = [
        f"{json.dumps(key, ensure_ascii=False)}:"
        f"{json.dumps(value, ensure_ascii=False, allow_nan=False)}"
        for key, value in header_fields.items()
    ]
    yield ("{" + ",".join(serialized_pairs) + ',"telemetry_minutes":[').encode("utf-8")

    first = True
    with closing(minutes_iter):
        for minute_json in minutes_iter:
            prefix = b"" if first else b","
            first = False
            yield prefix + minute_json.encode("utf-8")

    yield b"]}"


def _format_events_csv(events: Sequence[AlertEventOut]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=_EVENT_CSV_COLUMNS,
        extrasaction="ignore",
    )
    writer.writeheader()
    for event in events:
        row = event.model_dump(mode="json")
        row["metrics_snapshot"] = json.dumps(
            sanitize_finite(event.metrics_snapshot),
            ensure_ascii=False,
            allow_nan=False,
        )
        writer.writerow(row)
    return buffer.getvalue()


def _format_summary_csv(summary: ReportSummaryOut) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=_SUMMARY_CSV_COLUMNS,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerow(sanitize_finite(summary.model_dump(mode="json")))
    return buffer.getvalue()


class ReportService:
    """Builds structured session reports and UTF-8 JSON/CSV export payloads."""

    _telemetry: TelemetryRepository
    _events: EventRepository

    def __init__(
        self,
        telemetry: TelemetryRepository,
        events: EventRepository,
    ) -> None:
        self._telemetry = telemetry
        self._events = events

    def build_report(
        self,
        session_state: SessionStateOut,
        *,
        include_telemetry: bool = True,
        generated_at: str | None = None,
    ) -> ReportOut:
        """Assemble a complete ReportOut DTO from current repositories and state."""
        events = self._events.all_events()
        stats = self._telemetry.summary_stats()
        warning_count = sum(
            event.severity is EventSeverityEnum.WARNING for event in events
        )
        critical_count = sum(
            event.severity is EventSeverityEnum.CRITICAL for event in events
        )
        summary = ReportSummaryOut(
            minutes_total=int(stats["minutes_total"] or 0),
            events_total=len(events),
            warning_events=warning_count,
            critical_events=critical_count,
            assessment_status=session_state.health.status,
            max_cpu_temp_c=stats["max_cpu_temp_c"],
            max_cpu_temp_max_c=stats["max_cpu_temp_max_c"],
            max_gpu_temp_c=stats["max_gpu_temp_c"],
            throttle_minutes_count=int(stats["throttle_minutes_count"] or 0),
        )
        report_session = ReportSessionOut(
            session_id=session_state.session_id,
            state=session_state.state,
            mode=session_state.mode,
            file_id=session_state.file_id,
            filename=session_state.filename,
            active_model=session_state.active_model,
            model_version=session_state.model_version,
        )
        telemetry_minutes: list[TelemetryMinuteOut] | None = (
            self._load_archived_minutes() if include_telemetry else None
        )
        return ReportOut(
            report_version=SCHEMA_VERSION,
            generated_at=generated_at or utc_now_iso(),
            session=report_session,
            device=session_state.device.model_copy(),
            thresholds=session_state.thresholds.model_copy(),
            calibration=session_state.calibration.model_copy(),
            summary=summary,
            events=events,
            telemetry_minutes=telemetry_minutes,
        )

    def build_json_payload(
        self,
        session_state: SessionStateOut,
        *,
        include_telemetry: bool = True,
        generated_at: str | None = None,
    ) -> ReportExportPayload:
        """Build a UTF-8 JSON export payload, optionally streaming archived minutes."""
        report = self.build_report(
            session_state,
            include_telemetry=False,
            generated_at=generated_at,
        )
        headers = _build_attachment_headers(
            report.device.device_id,
            report.generated_at,
            "json",
        )
        if include_telemetry:
            minutes_iter = self._telemetry.iter_archived_minutes_json()
            return ReportExportPayload(
                media_type=_JSON_MEDIA_TYPE,
                headers=headers,
                stream=_stream_report_json(report, minutes_iter),
            )
        payload = sanitize_finite(
            report.model_dump(mode="json", exclude={"telemetry_minutes"})
        )
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return ReportExportPayload(
            media_type=_JSON_MEDIA_TYPE,
            headers=headers,
            content=body,
        )

    def build_csv_payload(
        self,
        session_state: SessionStateOut,
        *,
        include_telemetry: bool = True,
        generated_at: str | None = None,
    ) -> ReportExportPayload:
        """Build a UTF-8 CSV export payload with the event journal or summary row."""
        report = self.build_report(
            session_state,
            include_telemetry=False,
            generated_at=generated_at,
        )
        headers = _build_attachment_headers(
            report.device.device_id,
            report.generated_at,
            "csv",
        )
        csv_text = (
            _format_events_csv(report.events)
            if include_telemetry
            else _format_summary_csv(report.summary)
        )
        return ReportExportPayload(
            media_type=_CSV_MEDIA_TYPE,
            headers=headers,
            content=csv_text.encode("utf-8"),
        )

    def export(
        self,
        session_state: SessionStateOut,
        *,
        report_format: ReportFormat = "json",
        include_telemetry: bool = True,
        generated_at: str | None = None,
    ) -> ReportExportPayload:
        if report_format == "json":
            return self.build_json_payload(
                session_state,
                include_telemetry=include_telemetry,
                generated_at=generated_at,
            )
        if report_format == "csv":
            return self.build_csv_payload(
                session_state,
                include_telemetry=include_telemetry,
                generated_at=generated_at,
            )
        raise BadRequestError(f"Неподдерживаемый формат отчёта: '{report_format}'.")

    def _load_archived_minutes(self) -> list[TelemetryMinuteOut]:
        with closing(self._telemetry.iter_archived_minutes_json()) as minutes_iter:
            return [
                TelemetryMinuteOut.model_validate_json(line) for line in minutes_iter
            ]
