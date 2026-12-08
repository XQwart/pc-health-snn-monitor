"""Tests for JSON and CSV report export endpoints and archive streaming."""

from __future__ import annotations

import csv
import io
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from app.core.constants import DEMO_RECORDING_ID
from app.core.time_utils import format_utc_iso, parse_utc_iso

from .support import (
    API_PREFIX,
    make_minute_out,
    open_test_app,
    wait_for_state,
)


def _reject_non_finite(token: str) -> Any:
    raise AssertionError(f"Non-finite JSON constant encountered: {token}")


async def test_export_json_and_csv_after_demo_replay(tmp_path: Path) -> None:
    async with open_test_app(tmp_path) as (app, client):
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": DEMO_RECORDING_ID,
                "speed": 120.0,
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        await wait_for_state(app, "completed", timeout_s=15.0)

        json_full = await client.get(
            f"{API_PREFIX}/reports/export",
            params={"format": "json", "include_telemetry": "true"},
        )
        assert json_full.status_code == 200
        assert json_full.headers["content-type"] == "application/json; charset=utf-8"
        disposition = json_full.headers["content-disposition"]
        assert disposition.startswith('attachment; filename="pc-health-report-pc2-')
        assert disposition.endswith('.json"')
        assert "NaN" not in json_full.text
        assert "Infinity" not in json_full.text

        report = json.loads(json_full.text, parse_constant=_reject_non_finite)
        assert report["report_version"] == "1.0"
        assert report["summary"]["assessment_status"] != "unknown"
        assert report["summary"]["minutes_total"] == len(report["telemetry_minutes"])
        assert report["summary"]["minutes_total"] > 0
        assert report["summary"]["critical_events"] >= 1
        assert report["summary"]["throttle_minutes_count"] >= 5
        assert len(report["events"]) >= 1

        json_brief = await client.get(
            f"{API_PREFIX}/reports/export",
            params={"format": "json", "include_telemetry": "false"},
        )
        assert json_brief.status_code == 200
        assert json_brief.headers["content-type"] == "application/json; charset=utf-8"
        brief = json.loads(json_brief.text, parse_constant=_reject_non_finite)
        assert "telemetry_minutes" not in brief
        assert brief["summary"] == report["summary"]

        csv_events = await client.get(
            f"{API_PREFIX}/reports/export",
            params={"format": "csv", "include_telemetry": "true"},
        )
        assert csv_events.status_code == 200
        assert csv_events.headers["content-type"] == "text/csv; charset=utf-8"
        csv_disp = csv_events.headers["content-disposition"]
        assert csv_disp.startswith('attachment; filename="pc-health-report-pc2-')
        assert csv_disp.endswith('.csv"')
        assert "NaN" not in csv_events.text

        event_rows = list(csv.DictReader(io.StringIO(csv_events.text)))
        assert len(event_rows) == len(report["events"])
        assert any(row["code"] == "crit_cpu_throttle" for row in event_rows)

        csv_summary = await client.get(
            f"{API_PREFIX}/reports/export",
            params={"format": "csv", "include_telemetry": "false"},
        )
        assert csv_summary.status_code == 200
        assert csv_summary.headers["content-type"] == "text/csv; charset=utf-8"
        assert "NaN" not in csv_summary.text
        summary_rows = list(csv.DictReader(io.StringIO(csv_summary.text)))
        assert len(summary_rows) == 1
        assert summary_rows[0]["assessment_status"] != "unknown"
        assert int(summary_rows[0]["minutes_total"]) == (
            report["summary"]["minutes_total"]
        )

        invalid_fmt = await client.get(
            f"{API_PREFIX}/reports/export",
            params={"format": "xml"},
        )
        assert invalid_fmt.status_code == 422


async def test_streamed_json_report_archives_beyond_ring_buffer_and_survives_reset(
    tmp_path: Path,
) -> None:
    async with open_test_app(tmp_path) as (app, client):
        telemetry_repo = app.state.telemetry_repo
        report_service = app.state.report_service
        session_manager = app.state.session_manager

        base = parse_utc_iso("2026-12-07T00:00:00Z")
        for idx in range(1500):
            ts = format_utc_iso(base + timedelta(minutes=idx))
            telemetry_repo.add_minute(
                make_minute_out(ts, cpu_temp_c=80.0 if idx == 0 else 45.0)
            )

        payload = report_service.export(
            session_manager.snapshot(),
            report_format="json",
            include_telemetry=True,
        )
        assert payload.stream is not None
        assert payload.media_type == "application/json; charset=utf-8"

        parts: list[bytes] = []
        for chunk in payload.stream:
            if not parts:
                await client.post(f"{API_PREFIX}/session/reset")
            parts.append(chunk)

        parsed = json.loads(
            b"".join(parts).decode("utf-8"),
            parse_constant=_reject_non_finite,
        )
        assert parsed["summary"]["minutes_total"] == 1500
        assert parsed["summary"]["max_cpu_temp_c"] == 80.0
        assert len(parsed["telemetry_minutes"]) == 1500
        assert telemetry_repo.minutes_total == 0
