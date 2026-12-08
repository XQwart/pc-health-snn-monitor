import asyncio
import json
from collections import Counter

import httpx

from backend.app.services.predictor_service import ExternalModel


def test_external_adapter():
    from realtime_features.models import MinuteFeatureRecord

    seen = Counter()
    offline = False

    def server(req):
        seen[req.url.path] += 1
        if req.url.path == "/health":
            return httpx.Response(200, json={"ready": True, "status": "ok"})
        if req.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc1"})
        data = json.loads(req.content)
        assert (
            len(data["features"]) == 10 and data["features"]["cpu_temp_rel_c"] is None
        )
        if offline:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "device_id": "pc1",
                "timestamp": minute.timestamp,
                "target_timestamp": "2026-01-01T00:01:00Z",
                "pred_cpu_temp_c": 45,
                "model_name": "knp_snn",
            },
        )

    minute = MinuteFeatureRecord(
        "2026-01-01T00:00:00Z", "pc1", "pc", "", 60, cpu_temp_c=40
    )

    async def exercise():
        nonlocal offline
        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(server)
        ) as client:
            explicit = await ExternalModel(client, "persistence").predict(minute)
            assert not seen and not explicit["is_fallback"]
            adapter = ExternalModel(client, "auto", cooldown=0)
            assert (await adapter.predict(minute))["pred_cpu_temp_c"] == 45
            offline = True
            fallback = await adapter.predict(minute)
            assert fallback["is_fallback"] and fallback["pred_gpu_temp_c"] is None
            offline = False
            assert not (await adapter.predict(minute))["is_fallback"]
            assert seen["/reset"] == 2

    asyncio.run(exercise())


def test_fallback_incident_recovers_in_one_session(tmp_path):
    import csv
    import io
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from backend.app.core.constants import DEMO
    from backend.app.main import create_app

    from .support import API, wait_state

    calls = []

    def service(request):
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True, "status": "ok"})
        if request.url.path == "/reset":
            return httpx.Response(200, json={"device_id": "pc2", "status": "ok"})
        calls.append(body["timestamp"])
        if len(calls) == 2:
            return httpx.Response(200, json={"target_timestamp": "incorrect"})
        ts = datetime.fromisoformat(body["timestamp"].replace("Z", "+00:00"))
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": body["timestamp"],
                "target_timestamp": (ts + timedelta(minutes=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "pred_cpu_temp_c": 42.5,
                "model_name": "knp_snn",
            },
        )

    with DEMO.open() as stream:
        row = next(csv.DictReader(stream))
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=row.keys())
    writer.writeheader()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(180):
        writer.writerow(
            dict(
                row,
                timestamp=(start + timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        )
    app = create_app(uploads=tmp_path, transport=httpx.MockTransport(service))
    with TestClient(app) as c:
        result = c.post(
            API + "/session/upload",
            files={"file": ("test.csv", data.getvalue())},
            data={"auto_start": "true", "speed": 120},
        )
        assert result.status_code == 201
        app.state.session.model.cooldown = (
            0  # Exercise the next retry on the next recorded minute.
        )
        final = wait_state(c, "completed")
        assert final["active_model"] == "knp_snn" and len(calls) == 3
        report = c.get(API + "/reports/export").json()
        (event,) = report["events"]
        assert event["code"] == "knp_fallback" and event["status"] == "resolved"
        a, b, d = report["telemetry_minutes"]
        assert a["predicted_cpu_temp_c"] is None
        assert (
            b["predicted_cpu_temp_c"] == 42.5
            and d["predicted_cpu_temp_c"] == b["cpu_temp_c"]
        )
