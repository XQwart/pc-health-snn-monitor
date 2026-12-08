"""Tests for (mu + k * s) calibration, model isolation, chronology, and start races."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.core.time_utils import format_utc_iso, parse_utc_iso, utc_now
from app.main import create_app
from app.repositories.event_repository import EventRepository
from app.schemas.event_schemas import HealthStatusEnum
from app.schemas.stream_events import StreamEventType
from app.schemas.telemetry_schemas import (
    CalibrationStatusEnum,
    ForecastOut,
    TelemetryMinuteOut,
)
from app.schemas.threshold_schemas import GpuRuleEnum, ThresholdsOut
from app.services import overheating_detector as detector_mod
from app.services import residual_calibrator as calibrator_mod
from app.services.alert_service import (
    CODE_CALIBRATION_COMPLETED,
    CODE_CRIT_CPU_TEMP,
    CODE_CRIT_GPU_TEMP,
    CODE_CRIT_GPU_THROTTLE,
    CODE_DEV_CPU,
    CODE_FC_CPU,
    AlertService,
    EvaluationResult,
    OverheatingDetector,
    ResidualCalibrator,
)
from app.services.predictors import compute_forecast_bounds

from .support import (
    API_PREFIX,
    FakeKnpService,
    build_minute_series_csv,
    make_forecast_out,
    make_minute_out,
    make_probe_class,
    make_test_config,
    open_async_client,
    open_test_app,
    wait_for_state,
)

_BASE_ISO = "2026-11-07T10:00:00Z"


class _AsyncTransport(httpx.AsyncBaseTransport):
    def __init__(
        self, handler: Callable[[httpx.Request], Awaitable[httpx.Response]]
    ) -> None:
        self._handler = handler

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._handler(request)


def _ts(minute_idx: int) -> str:
    return format_utc_iso(parse_utc_iso(_BASE_ISO) + timedelta(minutes=minute_idx))


def _fc(
    origin_idx: int,
    *,
    pred_cpu: float | None = 45.0,
    model_name: str = "knp_snn",
    model_version: str = "v1",
    is_fallback: bool = False,
) -> ForecastOut:
    return make_forecast_out(
        _ts(origin_idx),
        pred_cpu_temp_c=pred_cpu,
        model_name=model_name,
        model_version=model_version,
    ).model_copy(update={"is_fallback": is_fallback})


def _minute_with_prev(
    idx: int,
    *,
    cpu_temp_c: float | None,
    previous: ForecastOut | None,
    stage: str = "normal",
    **overrides: Any,
) -> TelemetryMinuteOut:
    pred_cpu = previous.pred_cpu_temp_c if previous is not None else None
    filled = overrides.get("filled_fields", ())
    is_filled = bool(overrides.get("is_filled", "cpu_temp_c" in filled))
    residual = (
        cpu_temp_c - pred_cpu
        if cpu_temp_c is not None and pred_cpu is not None and not is_filled
        else None
    )
    return make_minute_out(
        _ts(idx),
        cpu_temp_c=cpu_temp_c,
        cpu_temp_max_c=overrides.pop(
            "cpu_temp_max_c",
            cpu_temp_c + 1.0 if cpu_temp_c is not None else None,
        ),
        stage=stage,
        predicted_cpu_temp_c=pred_cpu,
        residual_cpu_c=residual,
        **overrides,
    )


def _calibrate_service(
    service: AlertService,
    errors: list[float],
    thresholds: ThresholdsOut,
    *,
    start_idx: int = 0,
    model_version: str = "v1",
) -> tuple[int, ForecastOut, EvaluationResult]:
    base_temp = 45.0
    prev = _fc(start_idx, pred_cpu=base_temp, model_version=model_version)
    first_min = _minute_with_prev(
        start_idx, cpu_temp_c=base_temp, previous=None, stage="idle"
    )
    last_result = service.evaluate(
        first_min, prev, thresholds, previous_forecast=None, use_minute_baselines=True
    )
    for offset, err in enumerate(errors, start=1):
        idx = start_idx + offset
        fc = _fc(idx, pred_cpu=base_temp, model_version=model_version)
        minute = _minute_with_prev(
            idx, cpu_temp_c=base_temp + err, previous=prev, stage="normal"
        )
        last_result = service.evaluate(
            minute, fc, thresholds, previous_forecast=prev, use_minute_baselines=True
        )
        prev = fc
    return start_idx + len(errors), prev, last_result


async def _upload_series(
    client: httpx.AsyncClient,
    name: str,
    temps: list[float],
    *,
    device_id: str = "pc2",
    **series_opts: Any,
) -> str:
    csv_bytes = build_minute_series_csv(
        temps,
        device_id=device_id,
        step_s=60,
        **series_opts,
    )
    resp = await client.post(
        f"{API_PREFIX}/session/upload",
        files={"file": (name, csv_bytes)},
        data={"source": "unified", "device_id": device_id},
    )
    assert resp.status_code == 201, resp.text
    return str(resp.json()["file_id"])


def test_detector_and_calibrator_have_no_fastapi_dependency() -> None:
    for mod in (detector_mod, calibrator_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "fastapi" not in src
        assert "starlette" not in src


def test_calibration_four_vs_five_pairs_nonzero_mu_and_frozen_corridor() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut(deviation_sigma_k=3.0)

    errors_4 = [1.0, 2.0, 1.5, 2.5]
    idx, prev, res4 = _calibrate_service(service, errors_4, thresholds)
    assert res4.calibration.status is CalibrationStatusEnum.CALIBRATING
    assert res4.calibration.pairs_collected == 4
    assert res4.calibration.mean_error_cpu_c is None
    assert res4.calibration.deviation_cpu_c is None
    assert res4.health.status is HealthStatusEnum.CALIBRATING

    err5 = 3.0
    fc5 = _fc(idx + 1, pred_cpu=45.0)
    res5 = service.evaluate(
        _minute_with_prev(idx + 1, cpu_temp_c=45.0 + err5, previous=prev),
        fc5,
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    all_errors = [*errors_4, err5]
    expected_mu = statistics.fmean(all_errors)
    expected_s = statistics.stdev(all_errors)
    expected_bound = expected_mu + 3.0 * expected_s

    assert res5.calibration.status is CalibrationStatusEnum.CALIBRATED
    assert res5.calibration.pairs_collected == 5
    assert res5.calibration.mean_error_cpu_c == pytest.approx(expected_mu, abs=1e-4)
    assert res5.calibration.sigma_cpu_c == pytest.approx(expected_s, abs=1e-4)
    assert res5.calibration.deviation_cpu_c == pytest.approx(expected_bound, abs=1e-4)
    assert not math.isclose(expected_bound, 3.0 * expected_s)
    assert res5.health.status is HealthStatusEnum.NORMAL

    next_prev = fc5
    for step in range(1, 5):
        fc_k = _fc(idx + 1 + step, pred_cpu=45.0)
        service.evaluate(
            _minute_with_prev(idx + 1 + step, cpu_temp_c=70.0, previous=next_prev),
            fc_k,
            thresholds,
            previous_forecast=next_prev,
            use_minute_baselines=True,
        )
        next_prev = fc_k
    frozen = service.calibration_status(thresholds)
    assert frozen.pairs_collected == 5
    assert frozen.deviation_cpu_c == pytest.approx(expected_bound, abs=1e-4)


def test_calibration_zero_sigma_negative_bound_and_manual_override() -> None:
    cal = ResidualCalibrator(min_pairs=5)
    thresholds = ThresholdsOut(deviation_sigma_k=3.0)
    prev = _fc(0, pred_cpu=50.0)
    cal.observe(
        _minute_with_prev(0, cpu_temp_c=50.0, previous=None, stage="idle"),
        thresholds,
        active_forecast=prev,
    )
    for idx in range(1, 6):
        fc = _fc(idx, pred_cpu=50.0)
        cal.observe(
            _minute_with_prev(idx, cpu_temp_c=48.0, previous=prev, stage="idle"),
            thresholds,
            previous_forecast=prev,
            active_forecast=fc,
        )
        prev = fc

    status = cal.status(thresholds)
    assert status.status is CalibrationStatusEnum.CALIBRATED
    assert status.mean_error_cpu_c == -2.0
    assert status.sigma_cpu_c == 0.0
    assert status.deviation_cpu_c == -2.0
    assert compute_forecast_bounds(50.0, status.deviation_cpu_c) == (None, None)

    manual = cal.recalculate(ThresholdsOut(deviation_sigma_k=3.0, deviation_cpu_c=3.5))
    assert manual.deviation_cpu_c == 3.5
    assert compute_forecast_bounds(50.0, manual.deviation_cpu_c) == (46.5, 53.5)


def test_boundary_equality_for_deviation_forecast_and_critical_thresholds() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut(
        cpu_warn_c=82.0, cpu_crit_c=92.0, gpu_warn_c=81.0, gpu_crit_c=91.0
    )
    idx, prev, _ = _calibrate_service(service, [1.0, 2.0, 1.5, 2.5, 3.0], thresholds)
    bound = service.calibration_status(thresholds).deviation_cpu_c
    assert bound is not None

    for step in range(1, 5):
        cur = idx + step
        fc = _fc(cur, pred_cpu=50.0)
        prev_pred = prev.pred_cpu_temp_c or 50.0
        res = service.evaluate(
            _minute_with_prev(
                cur,
                cpu_temp_c=prev_pred + bound,
                cpu_temp_max_c=60.0,
                previous=prev,
                stage="poor_cooling",
            ),
            fc,
            thresholds,
            previous_forecast=prev,
            use_minute_baselines=True,
        )
        assert res.health.status is HealthStatusEnum.NORMAL
        assert res.emitted_events == []
        prev = fc

    cur = idx + 5
    fc_eq = _fc(cur, pred_cpu=82.0)
    res_eq = service.evaluate(
        _minute_with_prev(cur, cpu_temp_c=50.0, previous=prev, stage="poor_cooling"),
        fc_eq,
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    assert res_eq.health.status is HealthStatusEnum.NORMAL

    fc_gt = _fc(cur + 1, pred_cpu=82.1)
    res_gt = service.evaluate(
        _minute_with_prev(
            cur + 1, cpu_temp_c=50.0, previous=fc_eq, stage="poor_cooling"
        ),
        fc_gt,
        thresholds,
        previous_forecast=fc_eq,
        use_minute_baselines=True,
    )
    assert res_gt.health.status is HealthStatusEnum.WARNING
    assert res_gt.health.reasons == [CODE_FC_CPU]

    fc_cool = _fc(cur + 2, pred_cpu=70.0)
    res_crit = service.evaluate(
        _minute_with_prev(
            cur + 2,
            cpu_temp_c=80.0,
            cpu_temp_max_c=92.0,
            gpu_temp_c=91.0,
            previous=fc_gt,
            stage="cpu_stress",
        ),
        fc_cool,
        thresholds,
        previous_forecast=fc_gt,
        use_minute_baselines=True,
    )
    assert res_crit.health.status is HealthStatusEnum.CRITICAL
    assert set(res_crit.health.reasons) == {CODE_CRIT_CPU_TEMP, CODE_CRIT_GPU_TEMP}

    res_no_max = service.evaluate(
        _minute_with_prev(
            cur + 3,
            cpu_temp_c=92.0,
            cpu_temp_max_c=None,
            gpu_temp_c=60.0,
            previous=fc_cool,
            stage="cpu_stress",
        ),
        _fc(cur + 3, pred_cpu=70.0),
        thresholds,
        previous_forecast=fc_cool,
        use_minute_baselines=True,
    )
    assert res_no_max.health.status is HealthStatusEnum.CRITICAL
    assert res_no_max.health.reasons == [CODE_CRIT_CPU_TEMP]


@pytest.mark.parametrize(
    "break_mode", ["gap", "filled", "missing_prev", "history_reset"]
)
def test_dev_cpu_streak_broken_by_gap_filled_missing_prev_or_reset(
    break_mode: str,
) -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut()
    idx, prev, _ = _calibrate_service(service, [0.5, 0.5, 0.5, 0.5, 0.5], thresholds)
    high = 55.0

    fc1 = _fc(idx + 1, pred_cpu=50.0)
    service.evaluate(
        _minute_with_prev(idx + 1, cpu_temp_c=high, previous=prev, stage="stress"),
        fc1,
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    fc2 = _fc(idx + 2, pred_cpu=50.0)
    service.evaluate(
        _minute_with_prev(idx + 2, cpu_temp_c=high, previous=fc1, stage="stress"),
        fc2,
        thresholds,
        previous_forecast=fc1,
        use_minute_baselines=True,
    )

    next_idx = idx + 4 if break_mode == "gap" else idx + 3
    fc_break = _fc(next_idx, pred_cpu=50.0)
    break_prev: ForecastOut | None = (
        None
        if break_mode == "missing_prev"
        else (_fc(next_idx - 1, pred_cpu=50.0) if break_mode == "gap" else fc2)
    )
    break_min = _minute_with_prev(
        next_idx,
        cpu_temp_c=high,
        previous=break_prev,
        stage="stress",
        filled_fields=("cpu_temp_c",) if break_mode == "filled" else (),
        history_reset=(break_mode == "history_reset"),
    )
    res_break = service.evaluate(
        break_min,
        fc_break,
        thresholds,
        previous_forecast=break_prev,
        use_minute_baselines=True,
    )
    assert CODE_DEV_CPU not in res_break.health.reasons

    if break_mode != "gap":
        prev_after = fc_break
        for step in (1, 2):
            fc_step = _fc(next_idx + step, pred_cpu=50.0)
            r_step = service.evaluate(
                _minute_with_prev(
                    next_idx + step,
                    cpu_temp_c=high,
                    previous=prev_after,
                    stage="stress",
                ),
                fc_step,
                thresholds,
                previous_forecast=prev_after,
                use_minute_baselines=True,
            )
            assert CODE_DEV_CPU not in r_step.health.reasons
            prev_after = fc_step
        r_third = service.evaluate(
            _minute_with_prev(
                next_idx + 3, cpu_temp_c=high, previous=prev_after, stage="stress"
            ),
            _fc(next_idx + 3, pred_cpu=50.0),
            thresholds,
            previous_forecast=prev_after,
            use_minute_baselines=True,
        )
        assert r_third.health.reasons == [CODE_DEV_CPU]


def test_per_model_version_isolation_and_fallback_exclusion() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut()
    idx, _prev, _ = _calibrate_service(
        service, [0.5, 0.5, 0.5, 0.5], thresholds, model_version="v1"
    )
    assert service.calibration_status(thresholds).pairs_collected == 4

    fb_prev = _fc(
        idx,
        pred_cpu=45.0,
        model_name="persistence",
        model_version="1.0",
        is_fallback=True,
    )
    fc_v1 = _fc(idx + 1, pred_cpu=45.0, model_version="v1")
    res_fb = service.evaluate(
        _minute_with_prev(idx + 1, cpu_temp_c=45.5, previous=fb_prev, stage="idle"),
        fc_v1,
        thresholds,
        previous_forecast=fb_prev,
        use_minute_baselines=True,
    )
    assert res_fb.calibration.pairs_collected == 4

    v2_prev = _fc(idx + 1, pred_cpu=45.0, model_version="v2")
    v2_fc = _fc(idx + 2, pred_cpu=45.0, model_version="v2")
    res_v2 = service.evaluate(
        _minute_with_prev(idx + 2, cpu_temp_c=45.5, previous=v2_prev, stage="idle"),
        v2_fc,
        thresholds,
        previous_forecast=v2_prev,
        use_minute_baselines=True,
    )
    assert res_v2.calibration.status is CalibrationStatusEnum.CALIBRATING
    assert res_v2.calibration.pairs_collected == 1
    assert res_v2.forecast_deviation_cpu_c is None


def test_calibration_completion_event_uses_completed_profile_on_version_switch() -> (
    None
):
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut(deviation_sigma_k=3.0)
    errors_4 = [1.0, 2.0, 1.5, 2.5]
    idx, prev_v1, _ = _calibrate_service(
        service, errors_4, thresholds, model_version="v1"
    )

    err5 = 3.0
    fc_v2 = _fc(idx + 1, pred_cpu=45.0, model_version="v2")
    res = service.evaluate(
        _minute_with_prev(idx + 1, cpu_temp_c=45.0 + err5, previous=prev_v1),
        fc_v2,
        thresholds,
        previous_forecast=prev_v1,
        use_minute_baselines=True,
    )

    all_errors = [*errors_4, err5]
    expected_mu = statistics.fmean(all_errors)
    expected_s = statistics.stdev(all_errors)
    expected_dev = expected_mu + 3.0 * expected_s

    assert res.calibration.status is CalibrationStatusEnum.NOT_STARTED
    assert res.calibration.pairs_collected == 0
    assert res.forecast_deviation_cpu_c is None

    cal_events = [
        evt for evt in res.emitted_events if evt.code == CODE_CALIBRATION_COMPLETED
    ]
    assert len(cal_events) == 1
    snap = cal_events[0].metrics_snapshot
    assert snap["pairs_collected"] == 5
    assert snap["mean_error_cpu_c"] == pytest.approx(expected_mu, abs=1e-4)
    assert snap["sigma_cpu_c"] == pytest.approx(expected_s, abs=1e-4)
    assert snap["deviation_cpu_c"] == pytest.approx(expected_dev, abs=1e-4)
    assert "Собрано 5 спокойных минут" in cal_events[0].message
    assert f"μ = {expected_mu:.2f} °C" in cal_events[0].message


def test_knp_to_fallback_to_knp_resets_streak_and_restores_profile() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut()
    idx, prev, _ = _calibrate_service(
        service, [0.5, 0.5, 0.5, 0.5, 0.5], thresholds, model_version="v1"
    )

    for step in (1, 2):
        fc = _fc(idx + step, pred_cpu=45.0, model_version="v1")
        res = service.evaluate(
            _minute_with_prev(
                idx + step, cpu_temp_c=50.0, previous=prev, stage="poor_cooling"
            ),
            fc,
            thresholds,
            previous_forecast=prev,
            use_minute_baselines=True,
        )
        assert res.health.status is HealthStatusEnum.NORMAL
        prev = fc

    fb0 = _fc(
        idx + 3,
        pred_cpu=50.0,
        model_name="persistence",
        model_version="1.0",
        is_fallback=True,
    )
    res_fb0 = service.evaluate(
        _minute_with_prev(idx + 3, cpu_temp_c=45.5, previous=prev, stage="normal"),
        fb0,
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    assert res_fb0.forecast_deviation_cpu_c is None
    prev = fb0

    for step in range(4, 8):
        fb = _fc(
            idx + step,
            pred_cpu=50.0,
            model_name="persistence",
            model_version="1.0",
            is_fallback=True,
        )
        res = service.evaluate(
            _minute_with_prev(
                idx + step, cpu_temp_c=55.0, previous=prev, stage="poor_cooling"
            ),
            fb,
            thresholds,
            previous_forecast=prev,
            use_minute_baselines=True,
        )
        assert res.health.status is HealthStatusEnum.NORMAL
        assert res.forecast_deviation_cpu_c is None
        prev = fb

    knp_rec = _fc(idx + 8, pred_cpu=45.0, model_version="v1")
    res_rec = service.evaluate(
        _minute_with_prev(
            idx + 8, cpu_temp_c=55.0, previous=prev, stage="poor_cooling"
        ),
        knp_rec,
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    assert res_rec.health.status is HealthStatusEnum.NORMAL
    assert res_rec.forecast_deviation_cpu_c == 0.5
    prev = knp_rec

    for step in (9, 10):
        fc = _fc(idx + step, pred_cpu=45.0, model_version="v1")
        r_step = service.evaluate(
            _minute_with_prev(
                idx + step, cpu_temp_c=50.0, previous=prev, stage="poor_cooling"
            ),
            fc,
            thresholds,
            previous_forecast=prev,
            use_minute_baselines=True,
        )
        assert r_step.health.status is HealthStatusEnum.NORMAL
        prev = fc

    r_third = service.evaluate(
        _minute_with_prev(
            idx + 11, cpu_temp_c=50.0, previous=prev, stage="poor_cooling"
        ),
        _fc(idx + 11, pred_cpu=45.0, model_version="v1"),
        thresholds,
        previous_forecast=prev,
        use_minute_baselines=True,
    )
    assert r_third.health.status is HealthStatusEnum.WARNING
    assert r_third.health.reasons == [CODE_DEV_CPU]


def test_switching_between_two_calibrated_versions_resets_dev_streak() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut()
    idx1, _, _ = _calibrate_service(
        service, [0.5, 0.5, 0.5, 0.5, 0.5], thresholds, start_idx=0, model_version="v1"
    )
    idx2, prev_v2, _ = _calibrate_service(
        service,
        [0.5, 0.5, 0.5, 0.5, 0.5],
        thresholds,
        start_idx=idx1 + 2,
        model_version="v2",
    )

    prev = _fc(idx2, pred_cpu=45.0, model_version="v1")
    for step in (1, 2):
        fc = _fc(idx2 + step, pred_cpu=45.0, model_version="v1")
        res = service.evaluate(
            _minute_with_prev(
                idx2 + step, cpu_temp_c=50.0, previous=prev, stage="stress"
            ),
            fc,
            thresholds,
            previous_forecast=prev,
            use_minute_baselines=True,
        )
        assert CODE_DEV_CPU not in res.health.reasons
        prev = fc

    sw_prev = _fc(idx2 + 2, pred_cpu=45.0, model_version="v2")
    assert prev_v2.model_version == "v2"
    res_switch = service.evaluate(
        _minute_with_prev(idx2 + 3, cpu_temp_c=50.0, previous=sw_prev, stage="stress"),
        _fc(idx2 + 3, pred_cpu=45.0, model_version="v2"),
        thresholds,
        previous_forecast=sw_prev,
        use_minute_baselines=True,
    )
    assert CODE_DEV_CPU not in res_switch.health.reasons


def test_require_baseline_gates_pairs_and_ignores_late_thresholds_t_base() -> None:
    cal = ResidualCalibrator(min_pairs=5, require_baseline=True)
    late_thresholds = ThresholdsOut(t_base_cpu_c=42.0)

    prev = _fc(0, pred_cpu=42.0)
    cal.observe(
        _minute_with_prev(
            0, cpu_temp_c=42.0, previous=None, stage="idle", cpu_temp_base_c=None
        ),
        late_thresholds,
        active_forecast=prev,
    )
    for idx in range(1, 5):
        fc = _fc(idx, pred_cpu=42.0)
        cal.observe(
            _minute_with_prev(
                idx, cpu_temp_c=42.2, previous=prev, stage="idle", cpu_temp_base_c=None
            ),
            late_thresholds,
            previous_forecast=prev,
            active_forecast=fc,
        )
        prev = fc
    assert cal.status(late_thresholds).pairs_collected == 0

    fc5 = _fc(5, pred_cpu=42.0)
    cal.observe(
        _minute_with_prev(
            5, cpu_temp_c=42.3, previous=prev, stage="idle", cpu_temp_base_c=42.0
        ),
        late_thresholds,
        previous_forecast=prev,
        active_forecast=fc5,
    )
    assert cal.status(late_thresholds).pairs_collected == 0
    prev = fc5

    for idx in range(6, 11):
        fc = _fc(idx, pred_cpu=42.0)
        cal.observe(
            _minute_with_prev(
                idx,
                cpu_temp_c=42.0 + 0.1 * (idx - 5),
                previous=prev,
                stage="normal",
                cpu_temp_base_c=42.0,
            ),
            late_thresholds,
            previous_forecast=prev,
            active_forecast=fc,
        )
        prev = fc
    status = cal.status(late_thresholds)
    assert status.status is CalibrationStatusEnum.CALIBRATED
    assert status.pairs_collected == 5
    assert status.t_base_cpu_c == 42.0


def test_hardware_critical_and_forecast_warning_during_calibration() -> None:
    service = AlertService(EventRepository())
    thresholds = ThresholdsOut(cpu_warn_c=80.0, cpu_crit_c=92.0)

    fc0 = _fc(0, pred_cpu=85.0)
    res0 = service.evaluate(
        _minute_with_prev(
            0, cpu_temp_c=84.0, cpu_temp_max_c=93.0, previous=None, stage="idle"
        ),
        fc0,
        thresholds,
        previous_forecast=None,
        use_minute_baselines=True,
    )
    assert res0.health.status is HealthStatusEnum.CRITICAL
    assert res0.health.reasons == [CODE_CRIT_CPU_TEMP]

    fc1 = _fc(1, pred_cpu=83.0)
    res1 = service.evaluate(
        _minute_with_prev(
            1, cpu_temp_c=75.0, cpu_temp_max_c=78.0, previous=fc0, stage="idle"
        ),
        fc1,
        thresholds,
        previous_forecast=fc0,
        use_minute_baselines=True,
    )
    assert res1.health.status is HealthStatusEnum.WARNING
    assert res1.health.reasons == [CODE_FC_CPU]
    assert res1.calibration.status is CalibrationStatusEnum.CALIBRATING

    res2 = service.evaluate(
        _minute_with_prev(
            2,
            cpu_temp_c=None,
            cpu_temp_max_c=None,
            gpu_temp_c=None,
            gpu_throttle_reasons=0x40,
            previous=fc1,
        ),
        _fc(2, pred_cpu=None),
        thresholds,
        previous_forecast=fc1,
        use_minute_baselines=True,
    )
    assert res2.health.status is HealthStatusEnum.CRITICAL
    assert res2.health.reasons == [CODE_CRIT_GPU_THROTTLE]


def test_cpu_only_null_safety_and_gpu_throttle_bitmasks() -> None:
    detector = OverheatingDetector()
    thresholds = ThresholdsOut(
        gpu_warn_c=81.0, gpu_crit_c=91.0, gpu_rule=GpuRuleEnum.REFINED
    )

    cpu_only, _ = detector.evaluate(
        make_minute_out(_ts(0), cpu_temp_c=50.0, gpu_temp_c=None),
        _fc(0, pred_cpu=50.0),
        thresholds,
    )
    assert cpu_only.status is HealthStatusEnum.NORMAL

    no_gpu_temp, _ = detector.evaluate(
        make_minute_out(
            _ts(1), cpu_temp_c=50.0, gpu_temp_c=None, gpu_throttle_reasons=0x20
        ),
        None,
        thresholds,
    )
    assert no_gpu_temp.status is HealthStatusEnum.NORMAL

    no_gpu_warn, _ = detector.evaluate(
        make_minute_out(
            _ts(2), cpu_temp_c=50.0, gpu_temp_c=85.0, gpu_throttle_reasons=0x20
        ),
        None,
        ThresholdsOut(gpu_warn_c=None, gpu_rule=GpuRuleEnum.REFINED),
    )
    assert no_gpu_warn.status is HealthStatusEnum.NORMAL

    hw_without_warn, _ = detector.evaluate(
        make_minute_out(
            _ts(3), cpu_temp_c=50.0, gpu_temp_c=42.0, gpu_throttle_reasons=0x40
        ),
        None,
        ThresholdsOut(gpu_warn_c=None, gpu_rule=GpuRuleEnum.REFINED),
    )
    assert hw_without_warn.status is HealthStatusEnum.CRITICAL
    assert hw_without_warn.reasons == [CODE_CRIT_GPU_THROTTLE]


async def test_api_knp_fallback_recovery_isolation_and_bounds(
    tmp_path: Path,
) -> None:
    temps = [
        45.0,
        45.5,
        45.5,
        45.5,
        45.5,
        45.5,
        48.0,
        51.0,
        54.0,
        57.0,
        60.0,
        63.0,
        66.0,
        69.0,
    ]
    csv_bytes = build_minute_series_csv(
        temps,
        device_id="pc2",
        stage="idle",
        step_s=60,
        start_iso=_BASE_ISO,
    )
    knp = FakeKnpService(
        online=True,
        model_version="v1",
        fixed_pred_c=45.0,
        fail_predict_calls={7, 8, 9, 10},
    )
    async with open_test_app(
        tmp_path,
        knp=knp,
        knp_retry_cooldown_s=0.0,
    ) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("knp_fb.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]

        minute_by_ts: dict[str, dict[str, Any]] = {}
        with app.state.stream_broadcaster.subscription() as queue:
            started = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={"file_id": file_id, "model": "auto", "speed": 120.0},
            )
            assert started.status_code == 200
            await wait_for_state(app, "completed", timeout_s=10.0)
            while not queue.empty():
                env = queue.get_nowait()
                if env.type is StreamEventType.MINUTE:
                    minute_by_ts[env.payload["point"]["timestamp"]] = env.payload

        cal_m5 = minute_by_ts[_ts(5)]
        assert cal_m5["calibration"]["status"] == "calibrated"
        assert cal_m5["calibration"]["mean_error_cpu_c"] == 0.5
        assert cal_m5["calibration"]["sigma_cpu_c"] == 0.0
        assert cal_m5["calibration"]["deviation_cpu_c"] == 0.5
        assert cal_m5["forecast"]["lower_bound_c"] == 44.5
        assert cal_m5["forecast"]["upper_bound_c"] == 45.5

        for idx in (6, 7, 8, 9):
            payload = minute_by_ts[_ts(idx)]
            assert payload["forecast"]["is_fallback"] is True
            assert payload["forecast"]["lower_bound_c"] is None
            assert payload["forecast"]["upper_bound_c"] is None
            assert CODE_DEV_CPU not in payload["point"]["reasons"]

        recovered = minute_by_ts[_ts(10)]
        assert recovered["forecast"]["is_fallback"] is False
        assert recovered["forecast"]["lower_bound_c"] == 44.5
        assert recovered["forecast"]["upper_bound_c"] == 45.5
        assert CODE_DEV_CPU not in recovered["point"]["reasons"]

        assert CODE_DEV_CPU not in minute_by_ts[_ts(11)]["point"]["reasons"]
        assert CODE_DEV_CPU not in minute_by_ts[_ts(12)]["point"]["reasons"]
        assert minute_by_ts[_ts(13)]["point"]["reasons"] == [CODE_DEV_CPU]


async def test_api_fallback_persistence_excluded_from_knp_calibration(
    tmp_path: Path,
) -> None:
    knp = FakeKnpService(
        online=True,
        model_version="v1",
        fixed_pred_c=44.0,
        fail_predict_calls={3},
    )
    async with open_test_app(
        tmp_path,
        knp=knp,
        knp_retry_cooldown_s=0.0,
    ) as (app, client):
        file_id = await _upload_series(
            client,
            "fb_cal.csv",
            [45.0] * 8,
            start_iso=_BASE_ISO,
        )
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={"file_id": file_id, "model": "auto", "speed": 120.0},
        )
        assert started.status_code == 200
        final = await wait_for_state(app, "completed", timeout_s=10.0)
        cal = final["calibration"]
        assert cal["status"] == "calibrated"
        assert cal["pairs_collected"] == 5
        assert cal["mean_error_cpu_c"] == pytest.approx(1.0, abs=1e-4)
        assert cal["sigma_cpu_c"] == pytest.approx(0.0, abs=1e-4)
        assert cal["deviation_cpu_c"] == pytest.approx(1.0, abs=1e-4)


async def test_api_calibration_file_rejects_overlap_duplicate_future_and_wrong_device(
    tmp_path: Path,
) -> None:
    async with open_test_app(tmp_path) as (_, client):
        run_id = await _upload_series(
            client, "run.csv", [50.0, 51.0, 52.0], start_iso="2026-11-07T10:00:00Z"
        )
        dup_id = await _upload_series(
            client, "dup.csv", [50.0, 51.0, 52.0], start_iso="2026-11-07T10:00:00Z"
        )
        overlap_id = await _upload_series(
            client, "overlap.csv", [44.0, 45.0], start_iso="2026-11-07T09:59:00Z"
        )
        future_id = await _upload_series(
            client, "future.csv", [44.0, 45.0], start_iso="2026-11-07T10:10:00Z"
        )
        wrong_dev_id = await _upload_series(
            client,
            "pc9.csv",
            [44.0, 45.0],
            device_id="pc9",
            start_iso="2026-11-07T09:50:00Z",
        )

        for bad_cal_id in (run_id, dup_id, overlap_id, future_id, wrong_dev_id):
            resp = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={
                    "file_id": run_id,
                    "calibration_file_id": bad_cal_id,
                    "model": "persistence",
                },
            )
            assert resp.status_code == 422
            assert isinstance(resp.json()["detail"], str) and resp.json()["detail"]

        live_future_iso = format_utc_iso(
            (utc_now() + timedelta(minutes=5)).replace(second=0, microsecond=0)
        )
        live_future_id = await _upload_series(
            client,
            "live_future.csv",
            [44.0, 45.0],
            device_id="pc1",
            start_iso=live_future_iso,
        )
        live_resp = await client.post(
            f"{API_PREFIX}/session/start-live",
            json={
                "device_id": "pc1",
                "calibration_file_id": live_future_id,
                "model": "persistence",
            },
        )
        assert live_resp.status_code == 422
        assert isinstance(live_resp.json()["detail"], str)


async def test_api_calibration_file_precalibrates_t_base_and_corridor(
    tmp_path: Path,
) -> None:
    knp = FakeKnpService(online=True, model_version="v1", fixed_pred_c=45.0)
    async with open_test_app(tmp_path, knp=knp) as (app, client):
        cal_id = await _upload_series(
            client,
            "prior_cal.csv",
            [45.0, 46.0, 47.0, 46.5, 47.5, 48.0],
            start_iso="2026-11-07T09:50:00Z",
        )
        run_id = await _upload_series(
            client,
            "main_run.csv",
            [50.0, 51.0],
            stage="normal",
            start_iso="2026-11-07T10:00:00Z",
        )

        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": run_id,
                "calibration_file_id": cal_id,
                "model": "knp_snn",
                "speed": 120.0,
            },
        )
        assert started.status_code == 200
        body = started.json()
        expected_errors = [1.0, 2.0, 1.5, 2.5, 3.0]
        expected_mu = statistics.fmean(expected_errors)
        expected_s = statistics.stdev(expected_errors)
        assert body["calibration"]["status"] == "calibrated"
        assert body["calibration"]["pairs_collected"] == 5
        assert body["calibration"]["t_base_cpu_c"] == pytest.approx(46.75, abs=1e-4)
        assert body["calibration"]["mean_error_cpu_c"] == pytest.approx(
            expected_mu, abs=1e-4
        )
        assert body["calibration"]["sigma_cpu_c"] == pytest.approx(expected_s, abs=1e-4)
        assert body["calibration"]["deviation_cpu_c"] == pytest.approx(
            expected_mu + 3.0 * expected_s, abs=1e-4
        )
        await wait_for_state(app, "completed", timeout_s=10.0)


async def test_api_concurrent_starts_reserve_before_touching_knp(
    tmp_path: Path,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    knp_calls = {"predict": 0, "reset": 0}

    async def _gated_knp(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_name": "knp_snn",
                    "model_version": "v1",
                    "ready": True,
                },
            )
        if request.url.path == "/reset":
            knp_calls["reset"] += 1
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        knp_calls["predict"] += 1
        if knp_calls["predict"] == 1:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=10.0)
        body = json.loads(request.content.decode("utf-8"))
        ts_dt = parse_utc_iso(body["timestamp"])
        return httpx.Response(
            200,
            json={
                "device_id": body["device_id"],
                "timestamp": body["timestamp"],
                "target_timestamp": format_utc_iso(ts_dt + timedelta(minutes=1)),
                "pred_cpu_temp_c": 45.0,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
                "inference_ms": 1.2,
            },
        )

    async with httpx.AsyncClient(
        base_url="http://knp.test", transport=_AsyncTransport(_gated_knp)
    ) as knp_client:
        app = create_app(
            config=make_test_config(tmp_path),
            probe_factory=make_probe_class(),
            knp_http_client=knp_client,
        )
        async with open_async_client(app) as client:
            cal_id = await _upload_series(
                client,
                "cal.csv",
                [45.0, 45.0, 45.0, 45.0, 45.0, 45.0],
                start_iso="2026-11-07T09:50:00Z",
            )
            run_id = await _upload_series(
                client, "run.csv", [46.0], start_iso="2026-11-07T10:00:00Z"
            )

            bad = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={
                    "file_id": run_id,
                    "calibration_file_id": run_id,
                    "model": "knp_snn",
                },
            )
            assert bad.status_code == 422
            assert knp_calls == {"predict": 0, "reset": 0}

            payload = {
                "file_id": run_id,
                "calibration_file_id": cal_id,
                "model": "knp_snn",
                "speed": 120.0,
            }
            winner_task = asyncio.create_task(
                client.post(f"{API_PREFIX}/session/start-replay", json=payload)
            )
            await asyncio.wait_for(entered.wait(), timeout=5.0)

            loser = await client.post(
                f"{API_PREFIX}/session/start-replay", json=payload
            )
            assert loser.status_code == 409
            assert (await client.post(f"{API_PREFIX}/session/pause")).status_code == 409
            assert knp_calls == {"predict": 1, "reset": 1}

            release.set()
            winner = await asyncio.wait_for(winner_task, timeout=10.0)
            assert winner.status_code == 200
            await wait_for_state(app, "completed", timeout_s=10.0)


async def test_api_delayed_predict_does_not_leak_newer_t_base(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _slow_first_knp(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_name": "knp_snn",
                    "model_version": "v1",
                    "ready": True,
                },
            )
        if request.url.path == "/reset":
            return httpx.Response(200, json={"status": "ok", "device_id": "pc2"})
        body = json.loads(request.content.decode("utf-8"))
        if body["timestamp"] == _ts(0):
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=10.0)
        ts_dt = parse_utc_iso(body["timestamp"])
        return httpx.Response(
            200,
            json={
                "device_id": body["device_id"],
                "timestamp": body["timestamp"],
                "target_timestamp": format_utc_iso(ts_dt + timedelta(minutes=1)),
                "pred_cpu_temp_c": 44.5,
                "pred_gpu_temp_c": None,
                "model_name": "knp_snn",
                "model_version": "v1",
                "inference_ms": 1.0,
            },
        )

    async with httpx.AsyncClient(
        base_url="http://knp.test", transport=_AsyncTransport(_slow_first_knp)
    ) as knp_client:
        app = create_app(
            config=make_test_config(tmp_path),
            probe_factory=make_probe_class(),
            knp_http_client=knp_client,
        )
        async with open_async_client(app) as client:
            file_id = await _upload_series(
                client, "lag.csv", [45.0, 46.0], start_iso=_BASE_ISO
            )
            minute_payloads: list[dict[str, Any]] = []
            with app.state.stream_broadcaster.subscription() as queue:
                started = await client.post(
                    f"{API_PREFIX}/session/start-replay",
                    json={"file_id": file_id, "model": "knp_snn", "speed": 120.0},
                )
                assert started.status_code == 200
                await asyncio.wait_for(entered.wait(), timeout=5.0)

                patched = await client.patch(
                    f"{API_PREFIX}/thresholds", json={"t_base_cpu_c": 30.0}
                )
                assert patched.status_code == 200
                release.set()

                await wait_for_state(app, "completed", timeout_s=10.0)
                while not queue.empty():
                    env = queue.get_nowait()
                    if env.type is StreamEventType.MINUTE:
                        minute_payloads.append(env.payload)

            assert len(minute_payloads) == 2
            assert minute_payloads[0]["point"]["cpu_temp_base_c"] is None
            assert minute_payloads[0]["calibration"]["t_base_cpu_c"] is None
            assert minute_payloads[1]["point"]["cpu_temp_base_c"] == 30.0
            assert minute_payloads[1]["calibration"]["t_base_cpu_c"] == 30.0
