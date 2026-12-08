"""Tests for KNP hybrid-v2 contract, 409 retry, fallback/recovery, and history."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app.core.constants import DEMO_RECORDING_ID
from app.schemas.stream_events import StreamEventType
from app.services.feature_pipeline_service import FeaturePipelineService
from app.services.predictor_service import KnpInferenceClient, PredictorRouter
from realtime_features import MinuteFeatureProcessor, ProcessorConfig
from realtime_features.models import MinuteFeatureRecord

from .support import (
    API_PREFIX,
    KNP_HYBRID_V2_VERSION,
    LEGACY_DEMO_PATH,
    PRIMARY_DEMO_CSV,
    FakeKnpService,
    build_minute_series_csv,
    open_test_app,
    wait_for_state,
)


def _record(
    timestamp: str,
    *,
    cpu_temp_c: float | None = 52.0,
    cpu_util_pct: float | None = 20.0,
    mem_used_pct: float | None = 45.0,
    history_reset: bool = False,
) -> MinuteFeatureRecord:
    return MinuteFeatureRecord(
        timestamp=timestamp,
        device_id="pc2",
        source="pc",
        stage="idle",
        sample_count=60,
        cpu_temp_c=cpu_temp_c,
        cpu_util_pct=cpu_util_pct,
        mem_used_pct=mem_used_pct,
        history_reset=history_reset,
    )


@pytest.mark.parametrize("csv_path", [PRIMARY_DEMO_CSV, LEGACY_DEMO_PATH])
def test_feature_pipeline_1s_parity_with_reference_processor(csv_path: Path) -> None:
    reference = MinuteFeatureProcessor(
        ProcessorConfig(
            min_samples_per_min=30,
            enable_online_baseline_fallback=True,
        )
    )
    service = FeaturePipelineService()
    assert service.config.min_samples_per_min == 30

    ref_records: list[MinuteFeatureRecord] = []
    svc_records: list[MinuteFeatureRecord] = []
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ref_records.extend(reference.push(row))
            svc_records.extend(service.push_sample(row))
    ref_records.extend(reference.flush())
    svc_records.extend(service.flush())

    assert len(svc_records) == len(ref_records)
    assert [r.to_dict() for r in svc_records] == [r.to_dict() for r in ref_records]
    assert svc_records[0].cpu_temp_c is None


async def test_knp_hybrid_v2_predict_and_reset_contract() -> None:
    knp = FakeKnpService(online=True, model_version=KNP_HYBRID_V2_VERSION)
    async with knp.make_client() as http_client:
        client = KnpInferenceClient(http_client, base_url="http://knp.test")
        router = PredictorRouter(client, retry_cooldown_s=0.0)

        health = await router.check_health()
        assert health.connected is True
        assert health.model_version == KNP_HYBRID_V2_VERSION

        first = await router.predict(
            _record("2026-12-07T10:00:00Z", cpu_temp_c=52.0),
            requested_model="auto",
            deviation_cpu_c=2.5,
        )
        assert first.forecast.model_name == "knp_snn"
        assert first.forecast.model_version == KNP_HYBRID_V2_VERSION
        assert first.forecast.pred_cpu_temp_c == 52.5
        assert first.forecast.pred_gpu_temp_c is None
        assert first.forecast.lower_bound_c == 50.0
        assert first.forecast.upper_bound_c == 55.0
        assert first.forecast.is_fallback is False

        second = await router.predict(
            _record("2026-12-07T10:01:00Z", cpu_temp_c=53.0),
            requested_model="auto",
        )
        assert second.forecast.pred_cpu_temp_c == 53.5

        assert len(knp.predict_calls) == 2
        req0, req1 = knp.predict_calls
        assert req0["device_id"] == "pc2"
        assert datetime.fromisoformat(req0["timestamp"]).tzinfo is not None
        assert req0["history_reset"] is True
        assert req1["history_reset"] is False
        assert req0["features"]["cpu_temp_c"] == 52.0

        await router.reset_device("pc2", notify_remote=True)
        assert knp.reset_calls == [{"device_id": "pc2"}]


async def test_knp_409_conflict_retries_once_with_history_reset() -> None:
    knp = FakeKnpService(online=True, conflict_predict_calls={2})
    async with knp.make_client() as http_client:
        router = PredictorRouter(
            KnpInferenceClient(http_client, base_url="http://knp.test"),
            retry_cooldown_s=10.0,
        )
        await router.check_health()

        r1 = await router.predict(_record("2026-12-07T10:00:00Z", cpu_temp_c=50.0))
        r2 = await router.predict(_record("2026-12-07T10:01:00Z", cpu_temp_c=51.0))

        assert r1.forecast.is_fallback is False
        assert r2.forecast.is_fallback is False
        assert r2.forecast.pred_cpu_temp_c == 51.5
        assert router.is_in_fallback() is False
        assert len(knp.predict_calls) == 3
        assert knp.predict_calls[1]["history_reset"] is False
        assert knp.predict_calls[2]["history_reset"] is True


async def test_missing_cpu_temp_skips_knp_without_triggering_fallback() -> None:
    knp = FakeKnpService(online=True)
    async with knp.make_client() as http_client:
        router = PredictorRouter(
            KnpInferenceClient(http_client, base_url="http://knp.test"),
            retry_cooldown_s=60.0,
        )
        await router.check_health()

        skipped = await router.predict(
            _record("2026-12-07T10:00:00Z", cpu_temp_c=None)
        )
        assert skipped.forecast.pred_cpu_temp_c is None
        assert skipped.fallback_entered is False
        assert router.is_in_fallback() is False
        assert router.is_knp_connected() is True
        assert knp.predict_calls == []

        next_ok = await router.predict(
            _record("2026-12-07T10:01:00Z", cpu_temp_c=54.0)
        )
        assert next_ok.forecast.model_name == "knp_snn"
        assert next_ok.forecast.is_fallback is False
        assert len(knp.predict_calls) == 1


async def test_predictor_router_cooldown_and_explicit_persistence() -> None:
    now = 100.0
    knp = FakeKnpService(online=True, fail_predict_calls={1})
    async with knp.make_client() as http_client:
        router = PredictorRouter(
            KnpInferenceClient(http_client, base_url="http://knp.test"),
            retry_cooldown_s=10.0,
            monotonic=lambda: now,
        )
        await router.check_health()

        explicit = await router.predict(
            _record("2026-12-07T10:00:00Z", cpu_temp_c=50.0),
            requested_model="persistence",
        )
        assert explicit.forecast.model_name == "persistence"
        assert explicit.forecast.is_fallback is False
        assert knp.predict_calls == []

        failed = await router.predict(_record("2026-12-07T10:01:00Z", cpu_temp_c=51.0))
        assert failed.fallback_entered is True
        assert failed.forecast.is_fallback is True
        assert len(knp.predict_calls) == 1

        now += 5.0
        during_cooldown = await router.predict(
            _record("2026-12-07T10:02:00Z", cpu_temp_c=52.0)
        )
        assert during_cooldown.fallback_entered is False
        assert during_cooldown.forecast.is_fallback is True
        assert len(knp.predict_calls) == 1

        now += 6.0
        recovered = await router.predict(
            _record("2026-12-07T10:03:00Z", cpu_temp_c=53.0)
        )
        assert recovered.fallback_recovered is True
        assert recovered.forecast.model_name == "knp_snn"
        assert recovered.forecast.is_fallback is False
        assert len(knp.predict_calls) == 2


async def test_session_knp_fallback_and_recovery_broadcast_status_and_events(
    tmp_path: Path,
) -> None:
    csv_bytes = build_minute_series_csv(
        [50.0, 52.0, 54.0],
        device_id="pc2",
        stage="idle",
        step_s=60,
    )
    knp = FakeKnpService(
        online=True,
        model_version=KNP_HYBRID_V2_VERSION,
        fail_predict_calls={2},
    )
    async with open_test_app(
        tmp_path,
        knp=knp,
        knp_retry_cooldown_s=0.0,
    ) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("fallback_3m.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]

        status_models: list[str] = []
        event_statuses: list[tuple[str, str]] = []
        with app.state.stream_broadcaster.subscription() as queue:
            started = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={"file_id": file_id, "speed": 120.0, "model": "auto"},
            )
            assert started.status_code == 200
            final = await wait_for_state(app, "completed", timeout_s=5.0)
            while not queue.empty():
                env = queue.get_nowait()
                if env.type is StreamEventType.STATUS:
                    status_models.append(env.payload["active_model"])
                elif env.type is StreamEventType.EVENT:
                    event_statuses.append(
                        (env.payload["code"], env.payload["status"])
                    )

        assert final["active_model"] == "knp_snn"
        assert final["knp_connected"] is True
        assert "persistence" in status_models
        assert status_models[-1] == "knp_snn"
        assert ("knp_fallback", "active") in event_statuses
        assert ("knp_fallback", "resolved") in event_statuses

        events = (await client.get(f"{API_PREFIX}/events")).json()["items"]
        fallback_events = [e for e in events if e["code"] == "knp_fallback"]
        assert len(fallback_events) == 1
        assert fallback_events[0]["status"] == "resolved"
        assert fallback_events[0]["ended_at"] is not None
        assert "\u2014" not in fallback_events[0]["title"]


async def test_offline_knp_skips_doomed_reset_calls_on_start_and_reset(
    tmp_path: Path,
) -> None:
    knp = FakeKnpService(online=False)
    async with open_test_app(tmp_path, knp=knp) as (app, client):
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={"file_id": DEMO_RECORDING_ID, "speed": 120.0, "model": "auto"},
        )
        assert started.status_code == 200
        await wait_for_state(app, "completed", timeout_s=15.0)

        history = (await client.get(f"{API_PREFIX}/telemetry/history")).json()["items"]
        assert history[0]["sample_count"] == 15
        assert history[0]["cpu_temp_c"] is None

        reset_resp = await client.post(f"{API_PREFIX}/session/reset")
        assert reset_resp.status_code == 200
        assert knp.reset_calls == []


async def test_telemetry_history_minute_second_since_and_naive_422(
    tmp_path: Path,
) -> None:
    csv_bytes = build_minute_series_csv(
        [48.0, 49.0, 50.0, 51.0],
        device_id="pc2",
        stage="idle",
        step_s=60,
        start_iso="2026-12-07T10:00:00Z",
    )
    async with open_test_app(tmp_path) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("hist.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": uploaded.json()["file_id"],
                "speed": 120.0,
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        await wait_for_state(app, "completed", timeout_s=5.0)

        minutes = (
            await client.get(
                f"{API_PREFIX}/telemetry/history",
                params={"resolution": "minute", "limit": 10},
            )
        ).json()
        assert minutes["resolution"] == "minute"
        assert minutes["total"] == 4
        assert len(minutes["items"]) == 4

        seconds = (
            await client.get(
                f"{API_PREFIX}/telemetry/history",
                params={"resolution": "second", "limit": 2},
            )
        ).json()
        assert seconds["resolution"] == "second"
        assert seconds["total"] == 4
        assert len(seconds["items"]) == 2
        assert "sample_count" not in seconds["items"][0]

        since_iso = datetime(2026, 12, 7, 10, 1, 0, tzinfo=UTC).isoformat()
        filtered = (
            await client.get(
                f"{API_PREFIX}/telemetry/history",
                params={"resolution": "minute", "since": since_iso},
            )
        ).json()
        assert [p["timestamp"] for p in filtered["items"]] == [
            "2026-12-07T10:02:00Z",
            "2026-12-07T10:03:00Z",
        ]

        naive = await client.get(
            f"{API_PREFIX}/telemetry/history",
            params={"since": "2026-12-07T10:01:00"},
        )
        assert naive.status_code == 422
