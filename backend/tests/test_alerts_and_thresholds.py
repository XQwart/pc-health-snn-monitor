import asyncio
import csv
import io
import json
import math
from datetime import UTC, datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from backend.app.core.constants import DEMO
from backend.app.main import create_app
from backend.app.services.alert_service import unknown
from unified_format import unified_format as uf

from .support import API, wait_state


def test_baseline_patch_updates_minute_features(client):
    rows = DEMO.read_bytes().splitlines()[:92]
    uploaded = client.post(
        API + "/session/upload", files={"file": ("sample.csv", b"\n".join(rows))}
    )
    uploaded.raise_for_status()
    key = uploaded.json()["file_id"]

    # Calibration file must strictly precede replay's first minute; using the same file_id is 422.
    rejected = client.post(
        API + "/session/start-replay",
        json={"file_id": key, "calibration_file_id": key, "speed": 120, "model": "persistence"},
    )
    assert rejected.status_code == 422

    # Upload an earlier 1-minute calibration file (10:05:00..10:05:59 < 10:07:34).
    calib_csv = _build_replay_csv(
        [{"idx": -2, "stage": "idle", "cpu": 40.0, "gpu": 38.0, "gpu_thr": 1}],
        samples_per_min=60,
    )
    calib_up = client.post(
        API + "/session/upload", files={"file": ("calib.csv", calib_csv)}
    )
    calib_up.raise_for_status()
    calib_key = calib_up.json()["file_id"]

    started = client.post(
        API + "/session/start-replay",
        json={
            "file_id": key,
            "calibration_file_id": calib_key,
            "speed": 120,
            "model": "persistence",
        },
    )
    started.raise_for_status()
    assert started.json()["thresholds"]["t_base_cpu_c"] == 40.0
    updated = client.patch(API + "/thresholds", json={"t_base_cpu_c": 30})
    assert updated.json()["t_base_cpu_c"] == 30
    wait_state(client, "completed")
    points = client.get(API + "/telemetry/history").json()["items"]
    measured = next(p for p in points if p["cpu_temp_c"] is not None)
    assert measured["cpu_temp_base_c"] == 30
    assert measured["cpu_temp_rel_c"] == measured["cpu_temp_c"] - 30


def test_detector_incident(tmp_path):
    class Detector:
        def evaluate(self, minute, previous, forecast, thresholds):
            ts = minute["timestamp"]
            assert previous is None or previous["target_timestamp"] == ts
            assert forecast["target_timestamp"] > ts
            return unknown(ts), [
                {
                    "id": "test-event",
                    "device_id": "pc2",
                    "code": "test",
                    "severity": "info",
                    "title": "Тестовый инцидент",
                    "message": "test fixture",
                    "status": "resolved" if previous else "active",
                    "started_at": "2026-11-07T10:07:00Z",
                    "updated_at": ts,
                    "ended_at": ts if previous else None,
                    "metrics_snapshot": {},
                }
            ]

    with TestClient(create_app(uploads=tmp_path, detector_factory=Detector)) as c:
        with c.websocket_connect(API + "/ws/telemetry") as ws:
            data = b"\n".join(DEMO.read_bytes().splitlines()[:92])
            result = c.post(
                API + "/session/upload",
                files={"file": ("test.csv", data)},
            )
            assert result.status_code == 201, result.text
            c.post(
                API + "/session/start-replay",
                json={
                    "file_id": result.json()["file_id"],
                    "model": "persistence",
                    "speed": 120,
                },
            ).raise_for_status()
            statuses = []
            while len(statuses) < 2:
                msg = ws.receive_json()
                if msg["type"] == "event":
                    statuses.append(msg["payload"]["status"])
            assert statuses == ["active", "resolved"]
        wait_state(c, "completed")
        journal = c.get(API + "/events").json()
        assert journal["total"] == 1 and journal["active_count"] == 0
        assert c.get(API + "/reports/export").json()["events"] == journal["items"]
        assert "test-event" in c.get(API + "/reports/export?format=csv").text


def _build_replay_csv(
    minutes: list[dict],
    *,
    device_id: str = "pc2",
    samples_per_min: int = 30,
) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=uf.FIELDS)
    writer.writeheader()
    base = datetime(2026, 11, 7, 10, 0, tzinfo=UTC)
    for spec in minutes:
        ts_min = base + timedelta(minutes=spec["idx"])
        for sec in range(samples_per_min):
            writer.writerow(
                {
                    "timestamp": (ts_min + timedelta(seconds=sec)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "device_id": device_id,
                    "source": "pc",
                    "stage": spec.get("stage", "normal"),
                    "cpu_temp_c": f"{spec['cpu']:.1f}",
                    "cpu_temp_max_c": f"{spec.get('cpu_max', spec['cpu'] + 2.0):.1f}",
                    "cpu_util_pct": f"{spec.get('cpu_util', 20.0):.1f}",
                    "mem_used_pct": f"{spec.get('mem', 40.0):.1f}",
                    "gpu_temp_c": (
                        f"{spec['gpu']:.1f}" if spec.get("gpu") is not None else ""
                    ),
                    "gpu_power_w": "12.0" if spec.get("gpu") is not None else "",
                    "gpu_util_pct": "5.0" if spec.get("gpu") is not None else "",
                    "gpu_clock_mhz": "300" if spec.get("gpu") is not None else "",
                    "cpu_power_w": "",
                    "cpu_freq_mhz": "2400",
                    "cpu_throttle_cnt": str(spec.get("cpu_thr", 0)),
                    "gpu_throttle_reasons": (
                        str(spec["gpu_thr"])
                        if spec.get("gpu_thr") is not None
                        else ""
                    ),
                }
            )
    return buf.getvalue().encode("utf-8")


def _build_meta(device_id: str = "pc2") -> str:
    return json.dumps(
        {
            "format_version": "1.0",
            "source": "pc",
            "device_id": device_id,
            "step_s": 1,
            "device": {
                "type": "ноутбук",
                "model": "Deterministic Test Rig",
                "cpu": "Intel Core i5-13500H",
                "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
                "ram_gb": 16,
            },
            "fields_available": [
                "cpu_temp_c",
                "cpu_temp_max_c",
                "cpu_util_pct",
                "mem_used_pct",
                "gpu_temp_c",
                "gpu_power_w",
                "gpu_util_pct",
                "gpu_clock_mhz",
                "cpu_freq_mhz",
                "cpu_throttle_cnt",
                "gpu_throttle_reasons",
            ],
            "thresholds": {
                "cpu_warn_c": 82.0,
                "cpu_crit_c": 92.0,
                "gpu_warn_c": 81.0,
                "gpu_crit_c": 91.0,
                "gpu_power_limit_w": 60.0,
            },
            "recording": {"gpu_backend": "nvml"},
        }
    )


def build_deterministic_scenario():
    """Return (csv_bytes, meta_json, predictions_by_origin_ts) for replay verification."""
    # Minutes 0..4 idle (T_base median = 45.0), 5..9 normal (5 calibration pairs -> mu=1.0, s=0.5, dev=2.5),
    # 10..11 normal, 12..14 poor_cooling (3 exceedances: dev_cpu opens on 14),
    # 15..16 cooldown (recovery at 15, normal at 16).
    schedule = [
        (0, "idle", 45.0, 45.0),
        (1, "idle", 46.0, 45.5),
        (2, "idle", 45.0, 45.0),
        (3, "idle", 47.0, 46.0),
        (4, "idle", 45.0, 45.5),
        (5, "normal", 46.0, 45.5),
        (6, "normal", 47.0, 46.0),
        (7, "normal", 46.5, 45.0),
        (8, "normal", 46.5, 46.0),
        (9, "normal", 47.0, 46.5),
        (10, "normal", 48.0, 47.5),
        (11, "normal", 48.5, 48.0),
        (12, "poor_cooling", 52.0, 50.0),
        (13, "poor_cooling", 55.0, 53.0),
        (14, "poor_cooling", 60.0, 55.0),
        (15, "cooldown", 50.0, 47.0),
        (16, "cooldown", 47.5, 47.0),
    ]
    base = datetime(2026, 11, 7, 10, 0, tzinfo=UTC)
    minutes = [
        {"idx": idx, "stage": stage, "cpu": cpu, "gpu": 42.0, "gpu_thr": 0}
        for idx, stage, cpu, _ in schedule
    ]
    preds = {
        (base + timedelta(minutes=idx)).strftime("%Y-%m-%dT%H:%M:%SZ"): pred
        for idx, _, _, pred in schedule
    }
    return _build_replay_csv(minutes), _build_meta(), preds


def test_default_detector_deterministic_replay_and_report_parity(tmp_path):
    csv_bytes, meta_json, preds = build_deterministic_scenario()

    def knp_service(request):
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "ready": True,
                    "status": "ok",
                    "model_name": "knp_snn",
                    "model_version": "snn-m100-apr2022-hybrid-v2",
                },
            )
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        body = json.loads(request.content)
        origin = body["timestamp"]
        ts = datetime.fromisoformat(origin)
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": origin,
                "target_timestamp": (ts + timedelta(minutes=1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "pred_cpu_temp_c": preds[origin],
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "snn-m100-apr2022-hybrid-v2",
            },
        )

    app = create_app(uploads=tmp_path, transport=httpx.MockTransport(knp_service))
    with TestClient(app) as c:
        up = c.post(
            API + "/session/upload",
            files={
                "file": ("replay.csv", csv_bytes),
                "meta_file": ("replay.meta.json", meta_json),
            },
        )
        assert up.status_code == 201, up.text
        c.post(
            API + "/session/start-replay",
            json={"file_id": up.json()["file_id"], "model": "knp_snn", "speed": 120},
        ).raise_for_status()
        final = wait_state(c, "completed", timeout=18)
        assert final["health"]["status"] == "normal"

        report = c.get(API + "/reports/export?format=json&include_telemetry=true").json()
        csv_text = c.get(API + "/reports/export?format=csv&include_telemetry=true").text

        cal = report["calibration"]
        assert cal["status"] == "calibrated"
        assert cal["pairs_collected"] == 5
        assert cal["t_base_cpu_c"] == 45.0
        assert math.isclose(cal["mean_error_cpu_c"], 1.0, rel_tol=1e-12)
        assert math.isclose(cal["sigma_cpu_c"], 0.5, rel_tol=1e-12)
        assert math.isclose(cal["deviation_cpu_c"], 2.5, rel_tol=1e-12)
        assert math.isclose(report["thresholds"]["deviation_cpu_c"], 2.5, rel_tol=1e-12)
        assert final["forecast"]["lower_bound_c"] == 47.0 - 2.5
        assert final["forecast"]["upper_bound_c"] == 47.0 + 2.5
        assert report["summary"]["events_total"] == 1
        assert report["summary"]["warning_events"] == 1
        assert report["summary"]["critical_events"] == 0

        statuses_by_ts = {
            m["timestamp"]: (m["health_status"], m["reasons"], m["residual_cpu_c"])
            for m in report["telemetry_minutes"]
        }
        assert statuses_by_ts["2026-11-07T10:08:00Z"][0] == "calibrating"
        assert statuses_by_ts["2026-11-07T10:09:00Z"][0] == "normal"
        assert statuses_by_ts["2026-11-07T10:12:00Z"][0] == "normal"
        assert statuses_by_ts["2026-11-07T10:13:00Z"][0] == "normal"
        assert statuses_by_ts["2026-11-07T10:14:00Z"] == ("warning", ["dev_cpu"], 7.0)
        assert statuses_by_ts["2026-11-07T10:15:00Z"] == ("normal", [], -5.0)
        assert statuses_by_ts["2026-11-07T10:16:00Z"] == ("normal", [], 0.5)

        assert len(report["events"]) == 1
        evt = report["events"][0]
        assert evt["code"] == "dev_cpu"
        assert evt["status"] == "resolved"
        assert evt["started_at"] == "2026-11-07T10:14:00Z"
        assert evt["updated_at"] == "2026-11-07T10:15:00Z"
        assert evt["ended_at"] == "2026-11-07T10:15:00Z"
        assert evt["metrics_snapshot"]["cpu_temp_c"] == 60.0
        assert evt["metrics_snapshot"]["predicted_cpu_temp_c"] == 53.0
        assert evt["metrics_snapshot"]["residual_cpu_c"] == 7.0
        assert evt["metrics_snapshot"]["threshold_c"] == 2.5
        assert "третью минуту подряд" in evt["message"]
        assert "7,0 °C" in evt["message"] and "2,5 °C" in evt["message"]

        csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(csv_rows) == 1
        row = csv_rows[0]
        assert row["id"] == evt["id"]
        assert row["started_at"] == evt["started_at"]
        assert row["ended_at"] == evt["ended_at"]
        assert row["code"] == evt["code"]
        assert row["message"] == evt["message"]


def test_default_detector_cold_gpu_0x20_and_0x40_through_api(tmp_path):
    csv_bytes = _build_replay_csv(
        [
            {"idx": 0, "stage": "idle", "cpu": 45.0, "gpu": 45.0, "gpu_thr": 0x20},
            {"idx": 1, "stage": "idle", "cpu": 45.0, "gpu": 45.0, "gpu_thr": 0x40},
        ]
    )
    with TestClient(create_app(uploads=tmp_path)) as c:
        up = c.post(
            API + "/session/upload",
            files={
                "file": ("gpu_bits.csv", csv_bytes),
                "meta_file": ("gpu_bits.meta.json", _build_meta()),
            },
        )
        assert up.status_code == 201
        c.post(
            API + "/session/start-replay",
            json={"file_id": up.json()["file_id"], "model": "persistence", "speed": 120},
        ).raise_for_status()
        wait_state(c, "completed", timeout=10)
        report = c.get(API + "/reports/export").json()
        m0, m1 = report["telemetry_minutes"]
        assert m0["health_status"] == "calibrating"
        assert m1["health_status"] == "critical"
        assert m1["reasons"] == ["crit_gpu_throttle"]
        assert len(report["events"]) == 1
        assert report["events"][0]["started_at"] == m1["timestamp"]


def test_default_detector_calibration_file_and_history_reset(tmp_path):
    # Strictly prior calibration recording: minutes -6..-1 (09:54..09:59) precede run starting at 10:00.
    calib_csv = _build_replay_csv(
        [{"idx": i - 6, "stage": "idle", "cpu": 44.0 + (i % 2), "gpu": 40.0, "gpu_thr": 0} for i in range(6)]
    )
    # Open crit_cpu_temp at idx=0, 4-minute gap (idx=1..4 missing -> idx=5 triggers history_reset=True)
    # still critical at idx=5, then recovered at idx=6.
    run_csv = _build_replay_csv(
        [
            {"idx": 0, "stage": "cpu_stress", "cpu": 85.0, "cpu_max": 94.0, "gpu": 45.0, "gpu_thr": 0},
            {"idx": 5, "stage": "cpu_stress", "cpu": 86.0, "cpu_max": 95.0, "gpu": 45.0, "gpu_thr": 0},
            {"idx": 6, "stage": "cooldown", "cpu": 55.0, "cpu_max": 58.0, "gpu": 42.0, "gpu_thr": 0},
        ]
    )
    with TestClient(create_app(uploads=tmp_path)) as c:
        up_cal = c.post(
            API + "/session/upload",
            files={"file": ("cal.csv", calib_csv), "meta_file": ("cal.meta.json", _build_meta())},
        )
        up_run = c.post(
            API + "/session/upload",
            files={"file": ("run.csv", run_csv), "meta_file": ("run.meta.json", _build_meta())},
        )
        started = c.post(
            API + "/session/start-replay",
            json={
                "file_id": up_run.json()["file_id"],
                "calibration_file_id": up_cal.json()["file_id"],
                "model": "persistence",
                "speed": 120,
            },
        )
        started.raise_for_status()
        assert started.json()["calibration"]["status"] == "calibrated"
        assert started.json()["calibration"]["pairs_collected"] == 5

        final = wait_state(c, "completed", timeout=15)
        assert final["health"]["status"] == "normal"
        events = c.get(API + "/events").json()["items"]
        crit_events = [e for e in events if e["code"] == "crit_cpu_temp"]
        reset_events = [e for e in events if e["code"] == "history_reset"]
        assert len(crit_events) == 1
        assert crit_events[0]["status"] == "resolved"
        assert crit_events[0]["started_at"] == "2026-11-07T10:00:00Z"
        assert crit_events[0]["ended_at"] == "2026-11-07T10:06:00Z"
        assert len(reset_events) == 1


def test_fallback_persistence_excluded_from_knp_calibration(tmp_path):
    csv_bytes = _build_replay_csv(
        [{"idx": i, "stage": "idle", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0} for i in range(13)]
    )
    # Minute 4 fixes T_base; minutes 5..12 evaluate KNP; fail KNP on minute 7 (fallback at 8)
    failed_ts = "2026-11-07T10:07:00Z"

    def knp_service(request):
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"ready": True, "status": "ok", "model_name": "knp_snn", "model_version": "v1"}
            )
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        body = json.loads(request.content)
        if body["timestamp"] == failed_ts:
            return httpx.Response(503)
        ts = datetime.fromisoformat(body["timestamp"])
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": body["timestamp"],
                "target_timestamp": (ts + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "pred_cpu_temp_c": 44.0,  # error = 45.0 - 44.0 = +1.0 for every KNP pair
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
            },
        )

    app = create_app(uploads=tmp_path, transport=httpx.MockTransport(knp_service))
    with TestClient(app) as c:
        up = c.post(
            API + "/session/upload",
            files={"file": ("fb_cal.csv", csv_bytes), "meta_file": ("fb_cal.meta.json", _build_meta())},
        )
        c.post(
            API + "/session/start-replay",
            json={"file_id": up.json()["file_id"], "model": "auto", "speed": 120},
        ).raise_for_status()
        app.state.session.model.cooldown = 0
        final = wait_state(c, "completed", timeout=15)
        cal = final["calibration"]
        assert cal["status"] == "calibrated"
        assert cal["pairs_collected"] == 5
        # If persistence fallback (45.0 -> error 0.0) had entered KNP stats, mu would be < 1.0!
        assert math.isclose(cal["mean_error_cpu_c"], 1.0, rel_tol=1e-12)
        assert math.isclose(cal["sigma_cpu_c"], 0.0, abs_tol=1e-12)


def test_example_report_artifacts_and_sigma_k_patch(tmp_path):
    from backend.app.core.constants import ROOT

    examples_dir = ROOT / "backend/examples"
    json_report = json.loads((examples_dir / "example_report.json").read_text("utf-8"))
    csv_rows = list(
        csv.DictReader((examples_dir / "example_report.csv").read_text("utf-8").splitlines())
    )
    assert len(json_report["events"]) == 1
    assert len(csv_rows) == 1
    je, ce = json_report["events"][0], csv_rows[0]
    for key in ("id", "started_at", "ended_at", "code", "message"):
        assert je[key] == ce[key]
    cal = json_report["calibration"]
    assert cal["status"] == "calibrated" and cal["pairs_collected"] == 5
    assert math.isclose(
        cal["mean_error_cpu_c"] + 3 * cal["sigma_cpu_c"],
        cal["deviation_cpu_c"],
        rel_tol=1e-12,
    )

    # Verify PATCH /thresholds updates deviation_cpu_c when deviation_sigma_k changes.
    calib_csv = _build_replay_csv(
        [{"idx": i - 6, "stage": "idle", "cpu": 44.0 + (i % 2), "gpu": 40.0, "gpu_thr": 0} for i in range(6)]
    )
    run_csv = _build_replay_csv(
        [{"idx": 0, "stage": "normal", "cpu": 44.5, "gpu": 40.0, "gpu_thr": 0}]
    )
    with TestClient(create_app(uploads=tmp_path)) as c:
        up_cal = c.post(
            API + "/session/upload",
            files={"file": ("cal.csv", calib_csv), "meta_file": ("cal.meta.json", _build_meta())},
        )
        up_run = c.post(
            API + "/session/upload",
            files={"file": ("run.csv", run_csv), "meta_file": ("run.meta.json", _build_meta())},
        )
        c.post(
            API + "/session/start-replay",
            json={
                "file_id": up_run.json()["file_id"],
                "calibration_file_id": up_cal.json()["file_id"],
                "model": "persistence",
                "speed": 120,
            },
        ).raise_for_status()
        wait_state(c, "completed", timeout=10)
        cal_before = c.get(API + "/session/state").json()["calibration"]
        patched = c.patch(API + "/thresholds", json={"deviation_sigma_k": 2.0}).json()
        expected_dev = cal_before["mean_error_cpu_c"] + 2.0 * cal_before["sigma_cpu_c"]
        assert math.isclose(patched["deviation_cpu_c"], expected_dev, rel_tol=1e-12)


def test_calibration_chronology_rejects_same_and_overlapping_csv_under_different_ids(tmp_path):
    csv_a = _build_replay_csv(
        [{"idx": i, "stage": "idle", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0} for i in range(6)]
    )
    csv_overlapping = _build_replay_csv(
        [{"idx": i - 5, "stage": "idle", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0} for i in range(6)]
    )
    with TestClient(create_app(uploads=tmp_path)) as c:
        id_a = c.post(API + "/session/upload", files={"file": ("a.csv", csv_a)}).json()["file_id"]
        id_b = c.post(API + "/session/upload", files={"file": ("b.csv", csv_a)}).json()["file_id"]
        id_ov = c.post(
            API + "/session/upload", files={"file": ("ov.csv", csv_overlapping)}
        ).json()["file_id"]
        for bad_cal_id in (id_a, id_b, id_ov):
            res = c.post(
                API + "/session/start-replay",
                json={"file_id": id_a, "calibration_file_id": bad_cal_id, "model": "persistence"},
            )
            assert res.status_code == 422


def test_knp_to_fallback_to_knp_transition_through_api(tmp_path):
    # 0..4 idle (T_base=45), 5..9 normal (KNP calibrates to mu=0.5, s=0, dev=0.5),
    # 10..13 fallback (persistence, +3°C/min jump -> > 0.5 KNP bound, must NOT trigger dev_cpu!),
    # 14..17 KNP returns (14,15,16 exceed +3°C -> opens dev_cpu only on minute 16/17).
    schedule = [
        (0, "idle", 45.0),
        (1, "idle", 45.0),
        (2, "idle", 45.0),
        (3, "idle", 45.0),
        (4, "idle", 45.0),
        (5, "normal", 45.5),
        (6, "normal", 45.5),
        (7, "normal", 45.5),
        (8, "normal", 45.5),
        (9, "normal", 45.5),
        (10, "poor_cooling", 48.0),
        (11, "poor_cooling", 51.0),
        (12, "poor_cooling", 54.0),
        (13, "poor_cooling", 57.0),
        (14, "poor_cooling", 60.0),
        (15, "poor_cooling", 63.0),
        (16, "poor_cooling", 66.0),
        (17, "poor_cooling", 69.0),
    ]
    csv_bytes = _build_replay_csv(
        [{"idx": idx, "stage": stage, "cpu": cpu, "gpu": 42.0, "gpu_thr": 0} for idx, stage, cpu in schedule]
    )
    fallback_origins = {
        f"2026-11-07T10:{m:02d}:00Z" for m in (10, 11, 12, 13)
    }

    def knp_service(request):
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"ready": True, "status": "ok", "model_name": "knp_snn", "model_version": "v1"}
            )
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        body = json.loads(request.content)
        origin = body["timestamp"]
        if origin in fallback_origins:
            return httpx.Response(503)
        ts = datetime.fromisoformat(origin)
        # During normal (4..8 -> target 5..9), predict 45.0 so error = +0.5 -> dev = 0.5;
        # after recovery (14..17), predict 50.0 so actual 63,66,69 exceed by > 0.5.
        minute_num = ts.minute
        pred = 45.0 if minute_num <= 9 else 50.0
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": origin,
                "target_timestamp": (ts + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "pred_cpu_temp_c": pred,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
            },
        )

    app = create_app(uploads=tmp_path, transport=httpx.MockTransport(knp_service))
    with TestClient(app) as c, c.websocket_connect(API + "/ws/telemetry") as ws:
        ws.receive_json()  # initial snapshot
        up = c.post(
            API + "/session/upload",
            files={"file": ("knp_fb_knp.csv", csv_bytes), "meta_file": ("knp_fb_knp.meta.json", _build_meta())},
        )
        c.post(
            API + "/session/start-replay",
            json={"file_id": up.json()["file_id"], "model": "auto", "speed": 120},
        ).raise_for_status()
        app.state.session.model.cooldown = 0

        minute_msgs = {}
        while len(minute_msgs) < len(schedule):
            msg = ws.receive_json()
            if msg["type"] == "minute":
                minute_msgs[msg["payload"]["point"]["timestamp"]] = msg["payload"]

        wait_state(c, "completed", timeout=20)
        # At 10:09 (KNP calibrated): bounds present
        fc_09 = minute_msgs["2026-11-07T10:09:00Z"]["forecast"]
        assert fc_09["lower_bound_c"] == 45.0 - 0.5 and fc_09["upper_bound_c"] == 45.0 + 0.5

        # During fallback 10:10..10:13: display bounds MUST be None and NO dev_cpu opens
        for m in (10, 11, 12, 13):
            payload = minute_msgs[f"2026-11-07T10:{m:02d}:00Z"]
            assert payload["forecast"]["is_fallback"] is True
            assert payload["forecast"]["lower_bound_c"] is None
            assert payload["forecast"]["upper_bound_c"] is None
            assert "dev_cpu" not in payload["point"]["reasons"]

        # At 10:14: previous was fallback (streak=0), new forecast is KNP -> bounds restored!
        p14 = minute_msgs["2026-11-07T10:14:00Z"]
        assert p14["forecast"]["is_fallback"] is False
        assert p14["forecast"]["lower_bound_c"] == 50.0 - 0.5
        assert p14["point"]["health_status"] == "normal"
        # At 10:15, 10:16: 1st and 2nd KNP exceedances -> normal; 10:17: 3rd KNP exceedance -> dev_cpu!
        assert minute_msgs["2026-11-07T10:15:00Z"]["point"]["health_status"] == "normal"
        assert minute_msgs["2026-11-07T10:16:00Z"]["point"]["health_status"] == "normal"
        p17 = minute_msgs["2026-11-07T10:17:00Z"]["point"]
        assert p17["health_status"] == "warning" and p17["reasons"] == ["dev_cpu"]
        dev_events = [e for e in c.get(API + "/events").json()["items"] if e["code"] == "dev_cpu"]
        assert len(dev_events) == 1
        assert dev_events[0]["metrics_snapshot"]["model_name"] == "knp_snn"


def test_fast_replay_with_delayed_predict_does_not_leak_late_t_base(tmp_path):
    import asyncio

    # 5 idle minutes (T_base fixes on minute 4) + 2 normal minutes = ONLY 2 valid pairs after T_base!
    # If consumer read late processor baseline while predict() was slow, minutes 1..4 would falsely leak.
    csv_bytes = _build_replay_csv(
        [{"idx": i, "stage": "idle" if i < 5 else "normal", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0} for i in range(7)]
    )

    async def slow_knp(request):
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"ready": True, "status": "ok", "model_name": "knp_snn", "model_version": "v1"}
            )
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        body = json.loads(request.content)
        if body["timestamp"] == "2026-11-07T10:00:00Z":
            await asyncio.sleep(0.35)  # Give fast producer time to finish all 7 minutes first
        ts = datetime.fromisoformat(body["timestamp"])
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": body["timestamp"],
                "target_timestamp": (ts + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "pred_cpu_temp_c": 44.5,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
            },
        )

    app = create_app(uploads=tmp_path, transport=httpx.MockTransport(slow_knp))
    with TestClient(app) as c:
        up = c.post(
            API + "/session/upload",
            files={"file": ("lag.csv", csv_bytes), "meta_file": ("lag.meta.json", _build_meta())},
        )
        c.post(
            API + "/session/start-replay",
            json={"file_id": up.json()["file_id"], "model": "knp_snn", "speed": 120},
        ).raise_for_status()
        final = wait_state(c, "completed", timeout=15)
        assert final["calibration"]["status"] == "calibrating"
        assert final["calibration"]["pairs_collected"] == 2
        minutes = c.get(API + "/reports/export").json()["telemetry_minutes"]
        assert all(m["cpu_temp_base_c"] is None for m in minutes[:4])
        assert all(m["cpu_temp_base_c"] == 45.0 for m in minutes[4:])


class _AsyncMockTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self._handler = handler

    async def handle_async_request(self, request):
        return await self._handler(request)


def test_concurrent_starts_reserve_before_touching_knp(tmp_path):
    calib_csv = _build_replay_csv(
        [{"idx": i - 6, "stage": "idle", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0} for i in range(6)]
    )
    run_csv = _build_replay_csv(
        [{"idx": 0, "stage": "normal", "cpu": 45.0, "gpu": 40.0, "gpu_thr": 0}]
    )

    entered = asyncio.Event()
    release = asyncio.Event()
    knp_calls = {"predict": 0, "reset": 0}

    async def gated_knp(request):
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"ready": True, "status": "ok", "model_name": "knp_snn", "model_version": "v1"}
            )
        if request.url.path == "/reset":
            knp_calls["reset"] += 1
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        knp_calls["predict"] += 1
        if knp_calls["predict"] == 1:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=10.0)
        body = json.loads(request.content)
        ts = datetime.fromisoformat(body["timestamp"])
        return httpx.Response(
            200,
            json={
                "device_id": "pc2",
                "timestamp": body["timestamp"],
                "target_timestamp": (ts + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "pred_cpu_temp_c": 45.0,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
            },
        )

    async def _scenario():
        app = create_app(uploads=tmp_path, transport=_AsyncMockTransport(gated_knp))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as ac,
        ):
            cal_resp = await ac.post(
                API + "/session/upload",
                files={"file": ("cal.csv", calib_csv), "meta_file": ("cal.meta.json", _build_meta())},
            )
            cal_resp.raise_for_status()
            cal_id = cal_resp.json()["file_id"]

            run_resp = await ac.post(
                API + "/session/upload",
                files={"file": ("run.csv", run_csv), "meta_file": ("run.meta.json", _build_meta())},
            )
            run_resp.raise_for_status()
            run_id = run_resp.json()["file_id"]

            # Verify failed validation releases reservation cleanly.
            bad = await ac.post(
                API + "/session/start-replay",
                json={"file_id": run_id, "calibration_file_id": run_id, "model": "knp_snn"},
            )
            assert bad.status_code == 422
            assert knp_calls == {"predict": 0, "reset": 0}

            payload = {
                "file_id": run_id,
                "calibration_file_id": cal_id,
                "model": "knp_snn",
                "speed": 120,
            }
            winner_task = asyncio.create_task(ac.post(API + "/session/start-replay", json=payload))
            await asyncio.wait_for(entered.wait(), timeout=5.0)
            loser_resp = await ac.post(API + "/session/start-replay", json=payload)
            assert loser_resp.status_code == 409
            # While winner is blocked on its 1st calibration predict, loser must NOT have touched KNP.
            assert knp_calls == {"predict": 1, "reset": 1}
            release.set()
            winner_resp = await asyncio.wait_for(winner_task, timeout=10.0)
            assert winner_resp.status_code == 200

            deadline = asyncio.get_running_loop().time() + 10.0
            status_body = {}
            while asyncio.get_running_loop().time() < deadline:
                status_body = (await ac.get(API + "/session/state")).json()
                if status_body["state"] == "completed":
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError(f"session did not complete: {status_body}")

            # Winner only: 6 calibration minutes + 1 run minute = 7 predicts;
            # 1 reset at calibration start + 1 reset after calibration = 2 resets.
            assert knp_calls == {"predict": 7, "reset": 2}

    asyncio.run(_scenario())
