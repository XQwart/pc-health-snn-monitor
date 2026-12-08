"""Tests for overheating alerts, 3*sigma calibration, deduplication, and thresholds."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from app.core.constants import DEMO_RECORDING_ID
from app.core.time_utils import format_utc_iso, parse_utc_iso
from app.repositories.event_repository import EventRepository
from app.schemas.event_schemas import EventStatusEnum, HealthStatusEnum
from app.schemas.stream_events import StreamEventType
from app.schemas.telemetry_schemas import CalibrationStatusEnum
from app.schemas.threshold_schemas import GpuRuleEnum, ThresholdsOut
from app.services.alert_service import (
    CODE_CALIBRATION_COMPLETED,
    CODE_CRIT_CPU_TEMP,
    CODE_CRIT_CPU_THROTTLE,
    CODE_CRIT_GPU_THROTTLE,
    CODE_DEV_CPU,
    CODE_FC_CPU,
    AlertService,
    OverheatingDetector,
    ResidualCalibrator,
)

from .support import (
    API_PREFIX,
    build_minute_series_csv,
    make_forecast_out,
    make_minute_out,
    open_test_app,
    wait_for_state,
)


def _ts(offset_min: int) -> str:
    base = parse_utc_iso("2026-12-07T10:00:00Z")
    return format_utc_iso(base + timedelta(minutes=offset_min))


def _eval_deviation(
    detector: OverheatingDetector,
    thresholds: ThresholdsOut,
    minute_idx: int,
    residual: float,
    *,
    history_reset: bool = False,
) -> list[str]:
    minute = make_minute_out(
        _ts(minute_idx),
        cpu_temp_c=60.0 + residual,
        predicted_cpu_temp_c=60.0,
        residual_cpu_c=residual,
        history_reset=history_reset,
    )
    health, _ = detector.evaluate(
        minute,
        make_forecast_out(_ts(minute_idx), pred_cpu_temp_c=62.0),
        thresholds,
    )
    return health.reasons


async def test_demo_replay_detects_real_overheating_with_russian_descriptions(
    tmp_path: Path,
) -> None:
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
        final = await wait_for_state(app, "completed", timeout_s=15.0)
        assert final["health"]["status"] == "normal"
        assert final["health"]["title"]
        assert final["health"]["description"]
        assert "не подключён" not in final["health"]["description"]

        history = (await client.get(f"{API_PREFIX}/telemetry/history")).json()
        crit_minutes = [
            point
            for point in history["items"]
            if CODE_CRIT_CPU_THROTTLE in point["reasons"]
        ]
        assert len(crit_minutes) >= 5
        assert all(m["health_status"] == "critical" for m in crit_minutes)

        events_resp = (await client.get(f"{API_PREFIX}/events")).json()
        throttle_events = [
            item
            for item in events_resp["items"]
            if item["code"] == CODE_CRIT_CPU_THROTTLE
        ]
        assert len(throttle_events) == 1
        incident = throttle_events[0]
        assert incident["severity"] == "critical"
        assert incident["status"] == "resolved"
        assert incident["ended_at"] is not None
        assert incident["title"]
        assert incident["message"]


async def test_residual_calibrator_progression_event_and_zero_lag_forecast_bounds(
    tmp_path: Path,
) -> None:
    calm_temps = [50.0, 50.5, 51.0, 50.2, 50.8, 50.4, 50.9, 51.1]
    csv_bytes = build_minute_series_csv(calm_temps, step_s=60, stage="idle")
    async with open_test_app(tmp_path) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("calm.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]

        minute_envelopes = []
        with app.state.stream_broadcaster.subscription() as queue:
            started = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={"file_id": file_id, "speed": 120.0, "model": "persistence"},
            )
            assert started.status_code == 200
            final = await wait_for_state(app, "completed", timeout_s=5.0)
            while not queue.empty():
                env = queue.get_nowait()
                if env.type is StreamEventType.MINUTE:
                    minute_envelopes.append(env.payload)

        statuses = [m["calibration"]["status"] for m in minute_envelopes]
        assert statuses[0] == CalibrationStatusEnum.NOT_STARTED.value
        assert statuses[1:5] == [CalibrationStatusEnum.CALIBRATING.value] * 4
        assert statuses[5] == CalibrationStatusEnum.CALIBRATED.value
        assert minute_envelopes[5]["calibration"]["pairs_collected"] == 5
        assert minute_envelopes[5]["calibration"]["sigma_cpu_c"] > 0
        assert minute_envelopes[5]["calibration"]["deviation_cpu_c"] > 0

        for idx in (5, 6, 7):
            cal_dev = minute_envelopes[idx]["calibration"]["deviation_cpu_c"]
            fc = minute_envelopes[idx]["forecast"]
            assert fc["lower_bound_c"] == pytest.approx(
                fc["pred_cpu_temp_c"] - cal_dev, abs=1e-4
            )
            assert fc["upper_bound_c"] == pytest.approx(
                fc["pred_cpu_temp_c"] + cal_dev, abs=1e-4
            )

        forecast = final["forecast"]
        assert (
            forecast["lower_bound_c"]
            < forecast["pred_cpu_temp_c"]
            < forecast["upper_bound_c"]
        )

        events = (await client.get(f"{API_PREFIX}/events")).json()["items"]
        cal_events = [e for e in events if e["code"] == CODE_CALIBRATION_COMPLETED]
        assert len(cal_events) == 1
        assert cal_events[0]["severity"] == "info"
        assert cal_events[0]["metrics_snapshot"]["pairs_collected"] == 5


def test_dev_cpu_triggers_on_third_consecutive_minute_and_resets_on_drop() -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(deviation_cpu_c=3.0, consecutive_minutes=3)

    assert _eval_deviation(detector, thresholds, 0, 4.0) == []
    assert _eval_deviation(detector, thresholds, 1, 4.0) == []
    assert _eval_deviation(detector, thresholds, 2, 4.0) == [CODE_DEV_CPU]
    assert _eval_deviation(detector, thresholds, 3, 1.0) == []
    assert _eval_deviation(detector, thresholds, 4, 4.0) == []
    assert _eval_deviation(detector, thresholds, 5, 4.0) == []
    assert _eval_deviation(detector, thresholds, 6, 4.0) == [CODE_DEV_CPU]


def test_dev_cpu_streak_resets_on_time_gap_and_history_reset() -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(deviation_cpu_c=3.0, consecutive_minutes=3)

    assert _eval_deviation(detector, thresholds, 0, 4.0) == []
    assert _eval_deviation(detector, thresholds, 1, 4.0) == []
    assert _eval_deviation(detector, thresholds, 4, 4.0) == []
    assert _eval_deviation(detector, thresholds, 5, 4.0) == []
    assert _eval_deviation(detector, thresholds, 6, 4.0) == [CODE_DEV_CPU]
    assert _eval_deviation(detector, thresholds, 7, 4.0, history_reset=True) == []
    assert _eval_deviation(detector, thresholds, 8, 4.0) == []
    assert _eval_deviation(detector, thresholds, 9, 4.0) == []
    assert _eval_deviation(detector, thresholds, 10, 4.0) == [CODE_DEV_CPU]


def test_fc_cpu_triggers_only_when_forecast_exceeds_cpu_warn() -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(cpu_warn_c=82.0, cpu_crit_c=92.0)
    minute = make_minute_out(_ts(0), cpu_temp_c=78.0, cpu_temp_max_c=80.0)

    at_threshold, _ = detector.evaluate(
        minute, make_forecast_out(_ts(0), pred_cpu_temp_c=82.0), thresholds
    )
    assert at_threshold.status is HealthStatusEnum.NORMAL
    assert at_threshold.reasons == []

    above_threshold, _ = detector.evaluate(
        minute, make_forecast_out(_ts(0), pred_cpu_temp_c=83.5), thresholds
    )
    assert above_threshold.status is HealthStatusEnum.WARNING
    assert above_threshold.reasons == [CODE_FC_CPU]


def test_crit_cpu_temp_strictly_ignores_forward_filled_minutes() -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(cpu_warn_c=82.0, cpu_crit_c=92.0)

    filled_minute = make_minute_out(
        _ts(0),
        cpu_temp_c=95.0,
        cpu_temp_max_c=97.0,
        filled_fields=("cpu_temp_c", "cpu_temp_max_c"),
    )
    health_filled, _ = detector.evaluate(filled_minute, None, thresholds)
    assert CODE_CRIT_CPU_TEMP not in health_filled.reasons
    assert health_filled.status is HealthStatusEnum.NORMAL

    measured_minute = make_minute_out(
        _ts(1),
        cpu_temp_c=89.0,
        cpu_temp_max_c=93.0,
        filled_fields=(),
    )
    health_measured, _ = detector.evaluate(measured_minute, None, thresholds)
    assert health_measured.status is HealthStatusEnum.CRITICAL
    assert health_measured.reasons == [CODE_CRIT_CPU_TEMP]


@pytest.mark.parametrize(
    ("rule", "mask", "gpu_temp", "filled", "expected"),
    [
        (GpuRuleEnum.REFINED, 0x40, 60.0, (), True),
        (GpuRuleEnum.REFINED, 0x20, 75.0, (), False),
        (GpuRuleEnum.REFINED, 0x20, 81.0, (), True),
        (GpuRuleEnum.BASE, 0x20, 60.0, (), True),
        (GpuRuleEnum.BASE, 0x40, 60.0, (), True),
        (GpuRuleEnum.BASE, 0x01, 90.0, (), False),
        (GpuRuleEnum.REFINED, 0x40, 85.0, ("gpu_throttle_reasons",), False),
    ],
)
def test_crit_gpu_throttle_rules_refined_vs_base(
    rule: GpuRuleEnum,
    mask: int,
    gpu_temp: float,
    filled: tuple[str, ...],
    expected: bool,
) -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(gpu_warn_c=81.0, gpu_crit_c=91.0, gpu_rule=rule)
    minute = make_minute_out(
        _ts(0),
        cpu_temp_c=60.0,
        gpu_temp_c=gpu_temp,
        gpu_throttle_reasons=mask,
        filled_fields=filled,
    )
    health, _ = detector.evaluate(minute, None, thresholds)
    assert (CODE_CRIT_GPU_THROTTLE in health.reasons) is expected


def test_incident_deduplication_and_resolution_lifecycle() -> None:
    repo = EventRepository()
    service = AlertService(repo)
    thresholds = ThresholdsOut(cpu_warn_c=82.0, cpu_crit_c=92.0)

    r1 = service.evaluate(
        make_minute_out(_ts(0), cpu_temp_c=80.0, cpu_throttle_cnt=10), None, thresholds
    )
    assert len(r1.emitted_events) == 1
    first_id = r1.emitted_events[0].id
    assert r1.emitted_events[0].status is EventStatusEnum.ACTIVE

    r2 = service.evaluate(
        make_minute_out(_ts(1), cpu_temp_c=81.0, cpu_throttle_cnt=25), None, thresholds
    )
    assert len(r2.emitted_events) == 1
    assert r2.emitted_events[0].id == first_id
    assert r2.emitted_events[0].started_at == _ts(0)
    assert r2.emitted_events[0].updated_at == _ts(1)
    assert r2.emitted_events[0].status is EventStatusEnum.ACTIVE
    assert repo.active_count() == 1

    r3 = service.evaluate(
        make_minute_out(_ts(2), cpu_temp_c=55.0, cpu_throttle_cnt=0), None, thresholds
    )
    assert len(r3.emitted_events) == 1
    assert r3.emitted_events[0].id == first_id
    assert r3.emitted_events[0].status is EventStatusEnum.RESOLVED
    assert r3.emitted_events[0].ended_at == _ts(2)
    assert repo.active_count() == 0

    r4 = service.evaluate(
        make_minute_out(_ts(3), cpu_temp_c=85.0, cpu_throttle_cnt=5), None, thresholds
    )
    assert len(r4.emitted_events) == 1
    assert r4.emitted_events[0].id != first_id
    assert len(repo.all_events()) == 2


async def test_patch_thresholds_validation_t_base_and_corridor_recalculation(
    tmp_path: Path,
) -> None:
    calm_csv = build_minute_series_csv(
        [50.0, 50.6, 51.1, 50.3, 50.9, 50.5],
        step_s=60,
        stage="idle",
    )
    async with open_test_app(tmp_path) as (app, client):
        bad_cpu = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"cpu_warn_c": 92.0, "cpu_crit_c": 92.0},
        )
        assert bad_cpu.status_code == 400

        bad_merged = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"cpu_warn_c": 95.0},
        )
        assert bad_merged.status_code == 400

        bad_gpu = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"gpu_warn_c": 90.0, "gpu_crit_c": 85.0},
        )
        assert bad_gpu.status_code == 400

        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("cal.csv", calm_csv)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={"file_id": file_id, "speed": 120.0, "model": "persistence"},
        )
        assert started.status_code == 200
        await wait_for_state(app, "completed", timeout_s=5.0)

        state_before = (await client.get(f"{API_PREFIX}/session/state")).json()
        mean_err = state_before["calibration"]["mean_error_cpu_c"]
        sigma = state_before["calibration"]["sigma_cpu_c"]
        assert mean_err is not None
        assert sigma is not None and sigma > 0
        dev_3x = state_before["calibration"]["deviation_cpu_c"]
        assert dev_3x == pytest.approx(mean_err + 3.0 * sigma, abs=1e-3)

        sigma_patch = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"deviation_sigma_k": 2.0},
        )
        assert sigma_patch.status_code == 200
        state_2x = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert state_2x["calibration"]["deviation_cpu_c"] == pytest.approx(
            mean_err + 2.0 * sigma, abs=1e-3
        )

        manual_dev = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"deviation_cpu_c": 4.25},
        )
        assert manual_dev.status_code == 200
        state_manual = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert state_manual["calibration"]["deviation_cpu_c"] == 4.25

        online_base = app.state.feature_pipeline.get_baseline("pc2")
        assert online_base is not None

        set_base = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"t_base_cpu_c": 30.0},
        )
        assert set_base.status_code == 200
        assert set_base.json()["t_base_cpu_c"] == 30.0
        assert app.state.feature_pipeline.get_baseline("pc2") == 30.0
        assert (await client.get(f"{API_PREFIX}/session/state")).json()["calibration"][
            "t_base_cpu_c"
        ] == 30.0

        clear_base = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"t_base_cpu_c": None},
        )
        assert clear_base.status_code == 200
        assert clear_base.json()["t_base_cpu_c"] is None
        assert app.state.feature_pipeline.get_baseline("pc2") == online_base
        assert (await client.get(f"{API_PREFIX}/session/state")).json()["calibration"][
            "t_base_cpu_c"
        ] == online_base


async def test_patch_thresholds_clearing_manual_t_base_clears_calibration_when_idle(
    tmp_path: Path,
) -> None:
    async with open_test_app(tmp_path) as (app, client):
        patched = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"t_base_cpu_c": 45.0, "t_base_gpu_c": 40.0},
        )
        assert patched.status_code == 200
        state_set = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert state_set["calibration"]["t_base_cpu_c"] == 45.0
        assert state_set["calibration"]["t_base_gpu_c"] == 40.0

        cleared = await client.patch(
            f"{API_PREFIX}/thresholds",
            json={"t_base_cpu_c": None, "t_base_gpu_c": None},
        )
        assert cleared.status_code == 200
        assert cleared.json()["t_base_cpu_c"] is None
        assert cleared.json()["t_base_gpu_c"] is None
        assert app.state.feature_pipeline.get_baseline("pc1") is None
        assert app.state.feature_pipeline.get_gpu_baseline("pc1") is None

        state_cleared = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert state_cleared["calibration"]["t_base_cpu_c"] is None
        assert state_cleared["calibration"]["t_base_gpu_c"] is None


def test_residual_calibrator_unit_respects_manual_override_and_recalculate() -> None:
    calibrator = ResidualCalibrator(min_pairs=5)
    thresholds = ThresholdsOut(deviation_sigma_k=3.0)
    residuals = [0.2, -0.3, 0.4, -0.1, 0.5]
    for idx, res in enumerate(residuals):
        minute = make_minute_out(
            _ts(idx),
            cpu_temp_c=50.0 + res,
            predicted_cpu_temp_c=50.0,
            stage="idle",
        )
        just_done = calibrator.observe(minute, thresholds)
        assert just_done is (idx == 4)

    status = calibrator.status(thresholds)
    assert status.status is CalibrationStatusEnum.CALIBRATED
    assert status.mean_error_cpu_c is not None
    assert status.sigma_cpu_c is not None
    assert status.deviation_cpu_c == pytest.approx(
        status.mean_error_cpu_c + 3.0 * status.sigma_cpu_c, abs=1e-3
    )

    manual = calibrator.recalculate(
        ThresholdsOut(deviation_sigma_k=3.0, deviation_cpu_c=5.5)
    )
    assert manual.deviation_cpu_c == 5.5
