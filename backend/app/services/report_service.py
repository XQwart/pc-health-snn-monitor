import csv
import io
import json

from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..schemas.stream_events import now


class MinuteReportResponse(StreamingResponse):
    def __init__(self, report, snapshot, headers):
        prefix = JSONResponse(report).body[:-1] + b',"telemetry_minutes":['
        self.snapshot = snapshot

        def chunks():
            yield prefix
            yield from snapshot.chunks()
            yield b"]}"

        super().__init__(chunks(), media_type="application/json", headers=headers)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.snapshot.close()


def export(session, file_format, include_telemetry):
    state = session.snapshot()
    events = session.events.newest()
    summary = {
        "minutes_total": session.telemetry.minutes_total,
        "events_total": len(events),
        "warning_events": sum(e["severity"] == "warning" for e in events),
        "critical_events": sum(e["severity"] == "critical" for e in events),
        "assessment_status": state["health"]["status"],
    }
    summary.update(
        {"max_" + key: value for key, value in session.telemetry.maxima.items()}
    )
    generated = now()
    filename = (
        "pc-health-report-"
        + session.device["device_id"]
        + "-"
        + generated.replace(":", "").replace("-", "")
        + "."
        + file_format
    )
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    if file_format == "json":
        report = {
            "report_version": "1.0",
            "generated_at": generated,
            "summary": summary,
            "events": events,
            "session": {
                k: state[k]
                for k in (
                    "session_id",
                    "state",
                    "mode",
                    "filename",
                    "active_model",
                    "model_version",
                )
            },
            "device": session.device,
            "thresholds": session.thresholds,
            "calibration": session.calibration(),
        }
        if include_telemetry:
            snapshot = session.telemetry.archive_snapshot()
            if snapshot is not None:
                return MinuteReportResponse(report, snapshot, headers)
            report["telemetry_minutes"] = []
        return JSONResponse(report, headers=headers)
    stream = io.StringIO(newline="")
    if include_telemetry:
        fields = [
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
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    **event,
                    "metrics_snapshot": json.dumps(
                        event.get("metrics_snapshot", {}),
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                }
            )
    else:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    return Response(stream.getvalue(), media_type="text/csv", headers=headers)
