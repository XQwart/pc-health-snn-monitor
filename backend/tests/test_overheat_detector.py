import math
import statistics
import sys
from datetime import UTC, datetime, timedelta

import pytest

from backend.app.services.overheat_detector import OverheatingDetector


def _ts(minute_idx: int) -> str:
    base = datetime(2026, 11, 7, 10, 0, tzinfo=UTC)
    return (base + timedelta(minutes=minute_idx)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _minute(
    idx: int,
    *,
    device_id: str = "pc1",
    stage: str = "idle",
    cpu_temp_c: float | None = 45.0,
    cpu_temp_max_c: float | None = 47.0,
    gpu_temp_c: float | None = 40.0,
    cpu_throttle_cnt: int | None = 0,
    gpu_throttle_reasons: int | None = 0,
    is_filled: bool = False,
    filled_fields: list[str] | tuple[str, ...] = (),
    history_reset: bool = False,
    cpu_temp_base_c: float | None = None,
) -> dict:
    return {
        "timestamp": _ts(idx),
        "device_id": device_id,
        "source": "pc",
        "stage": stage,
        "cpu_temp_c": cpu_temp_c,
        "cpu_temp_max_c": cpu_temp_max_c,
        "gpu_temp_c": gpu_temp_c,
        "cpu_throttle_cnt": cpu_throttle_cnt,
        "gpu_throttle_reasons": gpu_throttle_reasons,
        "is_filled": is_filled,
        "filled_fields": list(filled_fields),
        "history_reset": history_reset,
        "cpu_temp_base_c": cpu_temp_base_c,
    }


def _forecast(
    origin_idx: int,
    *,
    pred_cpu: float | None = 45.0,
    pred_gpu: float | None = None,
    device_id: str = "pc1",
    model_name: str = "knp_snn",
    model_version: str = "v1",
    is_fallback: bool = False,
    target_idx: int | None = None,
) -> dict:
    return {
        "device_id": device_id,
        "timestamp": _ts(origin_idx),
        "target_timestamp": _ts(origin_idx + 1 if target_idx is None else target_idx),
        "pred_cpu_temp_c": pred_cpu,
        "pred_gpu_temp_c": pred_gpu,
        "model_name": model_name,
        "model_version": model_version,
        "is_fallback": is_fallback,
    }


def _thresholds(**overrides) -> dict:
    base = {
        "cpu_warn_c": 82.0,
        "cpu_crit_c": 92.0,
        "gpu_warn_c": 81.0,
        "gpu_crit_c": 91.0,
        "deviation_cpu_c": None,
        "deviation_gpu_c": None,
        "deviation_sigma_k": 3.0,
        "consecutive_minutes": 3,
        "gpu_rule": "refined",
        "t_base_cpu_c": None,
        "t_base_gpu_c": None,
    }
    base.update(overrides)
    return base


def _calibrate_detector(
    detector: OverheatingDetector,
    errors: list[float],
    *,
    thresholds: dict | None = None,
    start_idx: int = 0,
    base_temp: float = 45.0,
    model_version: str = "v1",
) -> tuple[int, dict, dict]:
    th = thresholds or _thresholds()
    # Minute 0 opens the sequence; pairs arrive on minutes 1..len(errors)
    prev = _forecast(start_idx, pred_cpu=base_temp, model_version=model_version)
    detector.evaluate(
        _minute(start_idx, cpu_temp_c=base_temp, stage="idle"),
        None,
        prev,
        th,
    )
    last_health = {}
    for offset, err in enumerate(errors, start=1):
        idx = start_idx + offset
        actual = base_temp + err
        fc = _forecast(idx, pred_cpu=base_temp, model_version=model_version)
        last_health, _ = detector.evaluate(
            _minute(idx, cpu_temp_c=actual, cpu_temp_max_c=actual + 1.0, stage="normal"),
            prev,
            fc,
            th,
        )
        prev = fc
    return start_idx + len(errors), prev, last_health


def test_overheat_detector_has_no_fastapi_dependency():
    import backend.app.services.overheat_detector as mod

    assert "fastapi" not in sys.modules or "fastapi" not in vars(mod)
    with open(mod.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert "fastapi" not in src and "starlette" not in src


def test_calibration_four_vs_five_pairs_and_nonzero_mu():
    detector = OverheatingDetector()
    th = _thresholds()

    errors_4 = [1.0, 2.0, 1.5, 2.5]
    idx, prev, health4 = _calibrate_detector(detector, errors_4, thresholds=th)
    cal4 = detector.calibration("pc1", thresholds=th)
    assert cal4["status"] == "calibrating"
    assert cal4["pairs_collected"] == 4
    assert cal4["deviation_cpu_c"] is None
    assert health4["status"] == "calibrating"
    assert "4 из 5" in health4["description"]

    # 5th pair with non-zero mean error (mu = 2.0)
    err5 = 3.0
    fc5 = _forecast(idx + 1, pred_cpu=45.0)
    health5, events5 = detector.evaluate(
        _minute(idx + 1, cpu_temp_c=45.0 + err5, cpu_temp_max_c=48.0, stage="normal"),
        prev,
        fc5,
        th,
    )
    all_errors = errors_4 + [err5]
    expected_mu = statistics.fmean(all_errors)
    expected_s = statistics.stdev(all_errors)
    expected_bound = expected_mu + 3.0 * expected_s

    cal5 = detector.calibration("pc1", thresholds=th)
    assert cal5["status"] == "calibrated"
    assert cal5["pairs_collected"] == 5
    assert math.isclose(cal5["mean_error_cpu_c"], expected_mu, rel_tol=1e-12)
    assert math.isclose(cal5["sigma_cpu_c"], expected_s, rel_tol=1e-12)
    assert math.isclose(cal5["deviation_cpu_c"], expected_bound, rel_tol=1e-12)
    assert not math.isclose(expected_bound, 3.0 * expected_s)
    assert health5["status"] == "normal"
    assert events5 == []

    # Post-calibration overheating must NOT widen the frozen corridor.
    next_prev = fc5
    for k in range(1, 5):
        m_idx = idx + 1 + k
        fc_k = _forecast(m_idx, pred_cpu=45.0)
        detector.evaluate(
            _minute(m_idx, cpu_temp_c=70.0, cpu_temp_max_c=72.0, stage="normal"),
            next_prev,
            fc_k,
            th,
        )
        next_prev = fc_k
    cal_after = detector.calibration("pc1", thresholds=th)
    assert cal_after["pairs_collected"] == 5
    assert math.isclose(cal_after["deviation_cpu_c"], expected_bound, rel_tol=1e-12)


def test_boundary_equality_rules():
    detector = OverheatingDetector()
    th = _thresholds(cpu_warn_c=82.0, cpu_crit_c=92.0, gpu_warn_c=81.0, gpu_crit_c=91.0)
    errors = [1.0, 2.0, 1.5, 2.5, 3.0]
    idx, prev, _ = _calibrate_detector(detector, errors, thresholds=th)
    bound = detector.calibration("pc1", thresholds=th)["deviation_cpu_c"]

    # Error exactly equal to bound for 4 consecutive minutes must NOT trigger dev_cpu.
    for step in range(1, 5):
        cur = idx + step
        prev_pred = prev["pred_cpu_temp_c"]
        fc = _forecast(cur, pred_cpu=50.0)
        health, events = detector.evaluate(
            _minute(
                cur,
                cpu_temp_c=prev_pred + bound,
                cpu_temp_max_c=60.0,
                stage="poor_cooling",
            ),
            prev,
            fc,
            th,
        )
        assert health["status"] == "normal"
        assert events == []
        prev = fc

    # Forecast strictly equal to cpu_warn_c must NOT trigger fc_cpu; strictly greater DOES.
    cur = idx + 5
    fc_eq = _forecast(cur, pred_cpu=82.0)
    health_eq, events_eq = detector.evaluate(
        _minute(cur, cpu_temp_c=50.0, cpu_temp_max_c=55.0, stage="poor_cooling"),
        prev,
        fc_eq,
        th,
    )
    assert health_eq["status"] == "normal"
    assert events_eq == []

    fc_gt = _forecast(cur + 1, pred_cpu=82.1)
    health_gt, events_gt = detector.evaluate(
        _minute(cur + 1, cpu_temp_c=50.0, cpu_temp_max_c=55.0, stage="poor_cooling"),
        fc_eq,
        fc_gt,
        th,
    )
    assert health_gt["status"] == "warning"
    assert health_gt["reasons"] == ["fc_cpu"]
    assert len(events_gt) == 1 and events_gt[0]["code"] == "fc_cpu"

    # cpu_temp_max_c == cpu_crit_c triggers crit_cpu_temp; gpu_temp_c == gpu_crit_c triggers crit_gpu_temp.
    fc_cool = _forecast(cur + 2, pred_cpu=70.0)
    health_crit, events_crit = detector.evaluate(
        _minute(
            cur + 2,
            cpu_temp_c=80.0,
            cpu_temp_max_c=92.0,
            gpu_temp_c=91.0,
            stage="cpu_stress",
        ),
        fc_gt,
        fc_cool,
        th,
    )
    assert health_crit["status"] == "critical"
    assert set(health_crit["reasons"]) == {"crit_cpu_temp", "crit_gpu_temp"}
    assert {e["code"] for e in events_crit if e["status"] == "active"} == {
        "crit_cpu_temp",
        "crit_gpu_temp",
    }

    # Without cpu_temp_max_c, measured cpu_temp_c >= cpu_crit_c triggers crit_cpu_temp.
    health_no_max, _ = detector.evaluate(
        _minute(
            cur + 3,
            cpu_temp_c=92.0,
            cpu_temp_max_c=None,
            gpu_temp_c=60.0,
            stage="cpu_stress",
        ),
        fc_cool,
        _forecast(cur + 3, pred_cpu=70.0),
        th,
    )
    assert health_no_max["status"] == "critical"
    assert health_no_max["reasons"] == ["crit_cpu_temp"]


def test_dev_cpu_triggers_strictly_on_third_minute_and_resolves_on_recovery():
    detector = OverheatingDetector()
    th = _thresholds()
    # Calibration errors with mu=1.0, s=0.5 -> bound=2.5 (using symmetric values: [0.5, 1.0, 1.0, 1.0, 1.5] -> mu=1, s=sqrt(0.5/4)=0.35355)
    errors = [0.5, 1.0, 1.0, 1.0, 1.5]
    idx, prev, _ = _calibrate_detector(detector, errors, thresholds=th)
    bound = detector.calibration("pc1", thresholds=th)["deviation_cpu_c"]

    # Exceedance minute 1 -> normal
    fc1 = _forecast(idx + 1, pred_cpu=50.0)
    h1, ev1 = detector.evaluate(
        _minute(idx + 1, cpu_temp_c=50.0 + bound + 1.0, cpu_temp_max_c=55.0, stage="poor_cooling"),
        prev,
        fc1,
        th,
    )
    assert h1["status"] == "normal" and ev1 == []

    # Exceedance minute 2 -> normal
    fc2 = _forecast(idx + 2, pred_cpu=50.0)
    h2, ev2 = detector.evaluate(
        _minute(idx + 2, cpu_temp_c=50.0 + bound + 1.5, cpu_temp_max_c=55.0, stage="poor_cooling"),
        fc1,
        fc2,
        th,
    )
    assert h2["status"] == "normal" and ev2 == []

    # Exceedance minute 3 -> warning!
    fc3 = _forecast(idx + 3, pred_cpu=50.0)
    h3, ev3 = detector.evaluate(
        _minute(idx + 3, cpu_temp_c=50.0 + bound + 2.0, cpu_temp_max_c=55.0, stage="poor_cooling"),
        fc2,
        fc3,
        th,
    )
    assert h3["status"] == "warning" and h3["reasons"] == ["dev_cpu"]
    assert len(ev3) == 1
    evt_id = ev3[0]["id"]
    assert ev3[0]["status"] == "active"
    assert ev3[0]["started_at"] == _ts(idx + 3)
    assert ev3[0]["ended_at"] is None
    assert ev3[0]["metrics_snapshot"]["forecast_timestamp"] == _ts(idx + 2)
    assert ev3[0]["metrics_snapshot"]["target_timestamp"] == _ts(idx + 3)
    assert math.isclose(ev3[0]["metrics_snapshot"]["exceedance_c"], bound + 2.0)

    # Exceedance minute 4 -> same incident id, updated_at advances
    fc4 = _forecast(idx + 4, pred_cpu=50.0)
    h4, ev4 = detector.evaluate(
        _minute(idx + 4, cpu_temp_c=50.0 + bound + 2.5, cpu_temp_max_c=55.0, stage="poor_cooling"),
        fc3,
        fc4,
        th,
    )
    assert h4["status"] == "warning"
    assert len(ev4) == 1
    assert ev4[0]["id"] == evt_id
    assert ev4[0]["started_at"] == _ts(idx + 3)
    assert ev4[0]["updated_at"] == _ts(idx + 4)
    assert ev4[0]["ended_at"] is None

    # Recovery minute 5 -> resolved with same id and ended_at
    fc5 = _forecast(idx + 5, pred_cpu=50.0)
    h5, ev5 = detector.evaluate(
        _minute(idx + 5, cpu_temp_c=50.0, cpu_temp_max_c=51.0, stage="cooldown"),
        fc4,
        fc5,
        th,
    )
    assert h5["status"] == "normal"
    assert len(ev5) == 1
    assert ev5[0]["id"] == evt_id
    assert ev5[0]["status"] == "resolved"
    assert ev5[0]["started_at"] == _ts(idx + 3)
    assert ev5[0]["ended_at"] == _ts(idx + 5)


@pytest.mark.parametrize("break_mode", ["gap", "filled", "missing_prev", "history_reset"])
def test_dev_cpu_streak_broken_by_gap_filled_missing_forecast_or_reset(break_mode: str):
    detector = OverheatingDetector()
    th = _thresholds()
    idx, prev, _ = _calibrate_detector(detector, [0.0, 0.5, -0.5, 0.2, -0.2], thresholds=th)
    bound = detector.calibration("pc1", thresholds=th)["deviation_cpu_c"]
    high = 50.0 + bound + 2.0

    # Two consecutive exceedances
    fc1 = _forecast(idx + 1, pred_cpu=50.0)
    detector.evaluate(_minute(idx + 1, cpu_temp_c=high, stage="poor_cooling"), prev, fc1, th)
    fc2 = _forecast(idx + 2, pred_cpu=50.0)
    detector.evaluate(_minute(idx + 2, cpu_temp_c=high, stage="poor_cooling"), fc1, fc2, th)

    # Third step breaks the streak in one of four ways
    if break_mode == "gap":
        next_idx = idx + 4  # skipped idx + 3
        fc_break = _forecast(next_idx, pred_cpu=50.0)
        h_break, ev_break = detector.evaluate(
            _minute(next_idx, cpu_temp_c=high, stage="poor_cooling"),
            _forecast(next_idx - 1, pred_cpu=50.0),
            fc_break,
            th,
        )
        # Note: after a gap, streak restarts; if a valid previous at t-1 was supplied,
        # streak is at most 1 (never 3!)
        assert h_break["status"] == "normal" and ev_break == []
        base_idx = next_idx
    elif break_mode == "filled":
        next_idx = idx + 3
        fc_break = _forecast(next_idx, pred_cpu=50.0)
        h_break, ev_break = detector.evaluate(
            _minute(
                next_idx,
                cpu_temp_c=high,
                is_filled=True,
                filled_fields=["cpu_temp_c"],
                stage="poor_cooling",
            ),
            fc2,
            fc_break,
            th,
        )
        assert h_break["status"] == "unknown" and ev_break == []
        base_idx = next_idx
    elif break_mode == "missing_prev":
        next_idx = idx + 3
        fc_break = _forecast(next_idx, pred_cpu=50.0)
        h_break, ev_break = detector.evaluate(
            _minute(next_idx, cpu_temp_c=high, stage="poor_cooling"),
            None,
            fc_break,
            th,
        )
        assert h_break["status"] == "normal" and ev_break == []
        base_idx = next_idx
    else:  # history_reset
        next_idx = idx + 3
        fc_break = _forecast(next_idx, pred_cpu=50.0)
        h_break, ev_break = detector.evaluate(
            _minute(next_idx, cpu_temp_c=high, history_reset=True, stage="poor_cooling"),
            fc2,
            fc_break,
            th,
        )
        assert h_break["status"] == "normal" and ev_break == []
        base_idx = next_idx

    # Two more exceedances after the break must STILL not trigger (only 2 consecutive or 1+2 if gap had prev)
    if break_mode != "gap":
        fc_a = _forecast(base_idx + 1, pred_cpu=50.0)
        h_a, _ = detector.evaluate(
            _minute(base_idx + 1, cpu_temp_c=high, stage="poor_cooling"),
            fc_break,
            fc_a,
            th,
        )
        assert h_a["status"] == "normal"
        fc_b = _forecast(base_idx + 2, pred_cpu=50.0)
        h_b, _ = detector.evaluate(
            _minute(base_idx + 2, cpu_temp_c=high, stage="poor_cooling"),
            fc_a,
            fc_b,
            th,
        )
        assert h_b["status"] == "normal"
        fc_c = _forecast(base_idx + 3, pred_cpu=50.0)
        h_c, ev_c = detector.evaluate(
            _minute(base_idx + 3, cpu_temp_c=high, stage="poor_cooling"),
            fc_b,
            fc_c,
            th,
        )
        assert h_c["status"] == "warning" and ev_c[0]["code"] == "dev_cpu"


def test_wrong_target_timestamp_device_fallback_and_model_version_isolation():
    detector = OverheatingDetector()
    th = _thresholds()

    # 4 valid v1 pairs
    idx, _prev, _ = _calibrate_detector(detector, [0.5, 0.5, 0.5, 0.5], thresholds=th, model_version="v1")

    # Wrong target_timestamp must be ignored
    fc_next = _forecast(idx + 1, pred_cpu=45.0, model_version="v1")
    wrong_prev = _forecast(idx, pred_cpu=45.0, model_version="v1", target_idx=idx + 99)
    detector.evaluate(_minute(idx + 1, cpu_temp_c=45.5, stage="idle"), wrong_prev, fc_next, th)
    assert detector.calibration("pc1", thresholds=th)["pairs_collected"] == 4

    # Mismatched device_id on previous must be ignored
    wrong_dev = _forecast(idx + 1, pred_cpu=45.0, device_id="pc99", model_version="v1")
    fc_next2 = _forecast(idx + 2, pred_cpu=45.0, model_version="v1")
    detector.evaluate(_minute(idx + 2, cpu_temp_c=45.5, stage="idle"), wrong_dev, fc_next2, th)
    assert detector.calibration("pc1", thresholds=th)["pairs_collected"] == 4

    # Fallback persistence must NOT enter KNP calibration
    fb_prev = _forecast(idx + 2, pred_cpu=45.0, model_name="persistence", model_version="1.0", is_fallback=True)
    fc_next3 = _forecast(idx + 3, pred_cpu=45.0, model_version="v1")
    detector.evaluate(_minute(idx + 3, cpu_temp_c=45.5, stage="idle"), fb_prev, fc_next3, th)
    assert detector.calibration("pc1", thresholds=th)["pairs_collected"] == 4

    # Different model_version ("v2") must NOT mix with "v1"
    v2_prev = _forecast(idx + 3, pred_cpu=45.0, model_version="v2")
    v2_fc = _forecast(idx + 4, pred_cpu=45.0, model_version="v2")
    detector.evaluate(_minute(idx + 4, cpu_temp_c=45.5, stage="idle"), v2_prev, v2_fc, th)
    cal_v2 = detector.calibration("pc1", thresholds=th)
    assert cal_v2["status"] == "calibrating"
    assert cal_v2["pairs_collected"] == 1


def test_hardware_critical_and_forecast_warning_during_calibration():
    detector = OverheatingDetector()
    th = _thresholds(cpu_warn_c=80.0, cpu_crit_c=92.0)

    # Minute 0 (calibrating): critical CPU max temp overrides calibrating banner
    fc0 = _forecast(0, pred_cpu=85.0)
    h0, ev0 = detector.evaluate(
        _minute(0, cpu_temp_c=84.0, cpu_temp_max_c=93.0, stage="idle"),
        None,
        fc0,
        th,
    )
    assert h0["status"] == "critical"
    assert set(h0["reasons"]) == {"crit_cpu_temp", "fc_cpu"}
    assert {e["code"] for e in ev0} == {"crit_cpu_temp", "fc_cpu"}
    assert detector.calibration("pc1", thresholds=th)["status"] == "calibrating"

    # Minute 1 (still calibrating): forecast warning overrides calibrating banner
    fc1 = _forecast(1, pred_cpu=83.0)
    h1, _ = detector.evaluate(
        _minute(1, cpu_temp_c=75.0, cpu_temp_max_c=78.0, stage="idle"),
        fc0,
        fc1,
        th,
    )
    assert h1["status"] == "warning"
    assert h1["reasons"] == ["fc_cpu"]
    assert detector.calibration("pc1", thresholds=th)["status"] == "calibrating"

    # Even if cpu_temp_c is None, hardware GPU 0x40 critical takes priority over unknown
    h2, _ = detector.evaluate(
        _minute(2, cpu_temp_c=None, cpu_temp_max_c=None, gpu_temp_c=None, gpu_throttle_reasons=0x40),
        fc1,
        _forecast(2, pred_cpu=None),
        th,
    )
    assert h2["status"] == "critical"
    assert "crit_gpu_throttle" in h2["reasons"]


def test_cpu_only_and_gpu_throttle_bitmasks():
    detector = OverheatingDetector()
    th = _thresholds(gpu_warn_c=81.0, gpu_crit_c=91.0)
    idx, prev, _ = _calibrate_detector(detector, [0.0, 0.1, -0.1, 0.2, -0.2], thresholds=th)

    # CPU-only minute: all GPU metrics and pred_gpu_temp_c are None
    fc = _forecast(idx + 1, pred_cpu=50.0, pred_gpu=None)
    h_cpu_only, ev_cpu_only = detector.evaluate(
        _minute(idx + 1, cpu_temp_c=50.0, cpu_temp_max_c=55.0, gpu_temp_c=None, gpu_throttle_reasons=None),
        prev,
        fc,
        th,
    )
    assert h_cpu_only["status"] == "normal" and ev_cpu_only == []

    # Bit 0x20 strictly below gpu_warn_c (50 < 81) -> NOT critical
    fc2 = _forecast(idx + 2, pred_cpu=50.0)
    h_cold_sw, ev_cold_sw = detector.evaluate(
        _minute(idx + 2, cpu_temp_c=50.0, gpu_temp_c=50.0, gpu_throttle_reasons=0x20),
        fc,
        fc2,
        th,
    )
    assert h_cold_sw["status"] == "normal" and ev_cold_sw == []

    # Bit 0x20 with missing gpu_temp_c or missing gpu_warn_c -> NOT critical
    fc3 = _forecast(idx + 3, pred_cpu=50.0)
    h_no_temp, _ = detector.evaluate(
        _minute(idx + 3, cpu_temp_c=50.0, gpu_temp_c=None, gpu_throttle_reasons=0x20),
        fc2,
        fc3,
        th,
    )
    assert h_no_temp["status"] == "normal"

    fc4 = _forecast(idx + 4, pred_cpu=50.0)
    h_no_thresh, _ = detector.evaluate(
        _minute(idx + 4, cpu_temp_c=50.0, gpu_temp_c=85.0, gpu_throttle_reasons=0x20),
        fc3,
        fc4,
        _thresholds(gpu_warn_c=None),
    )
    assert h_no_thresh["status"] == "normal"

    # Bit 0x20 at gpu_warn_c (81.0 >= 81.0) -> critical
    fc5 = _forecast(idx + 5, pred_cpu=50.0)
    h_hot_sw, ev_hot_sw = detector.evaluate(
        _minute(idx + 5, cpu_temp_c=50.0, gpu_temp_c=81.0, gpu_throttle_reasons=0x20),
        fc4,
        fc5,
        th,
    )
    assert h_hot_sw["status"] == "critical"
    assert h_hot_sw["reasons"] == ["crit_gpu_throttle"]
    assert ev_hot_sw[0]["status"] == "active"

    # Recovery confirmed when gpu_temp_c drops below gpu_warn_c
    fc6 = _forecast(idx + 6, pred_cpu=50.0)
    h_rec, ev_rec = detector.evaluate(
        _minute(idx + 6, cpu_temp_c=50.0, gpu_temp_c=75.0, gpu_throttle_reasons=0x20),
        fc5,
        fc6,
        th,
    )
    assert h_rec["status"] == "normal"
    assert ev_rec[0]["status"] == "resolved" and ev_rec[0]["ended_at"] == _ts(idx + 6)

    # Bit 0x40 standalone (even with cold or None GPU temperature and None gpu_warn_c) -> critical
    fc7 = _forecast(idx + 7, pred_cpu=50.0)
    h_hw, ev_hw = detector.evaluate(
        _minute(idx + 7, cpu_temp_c=50.0, gpu_temp_c=42.0, gpu_throttle_reasons=0x40),
        fc6,
        fc7,
        _thresholds(gpu_warn_c=None),
    )
    assert h_hw["status"] == "critical"
    assert h_hw["reasons"] == ["crit_gpu_throttle"]
    assert ev_hw[0]["status"] == "active"


def test_telemetry_loss_does_not_falsely_resolve_and_history_reset_preserves_incident():
    detector = OverheatingDetector()
    th = _thresholds()
    idx, prev, _ = _calibrate_detector(detector, [0.0, 0.1, -0.1, 0.1, -0.1], thresholds=th)

    # Open crit_cpu_temp
    fc1 = _forecast(idx + 1, pred_cpu=70.0)
    _, ev1 = detector.evaluate(
        _minute(idx + 1, cpu_temp_c=80.0, cpu_temp_max_c=94.0, stage="cpu_stress"),
        prev,
        fc1,
        th,
    )
    evt_id = ev1[0]["id"]

    # Sensor drops out (filled/missing temp) -> MUST NOT resolve open crit_cpu_temp
    fc2 = _forecast(idx + 2, pred_cpu=None)
    h2, ev2 = detector.evaluate(
        _minute(idx + 2, cpu_temp_c=None, cpu_temp_max_c=None, stage="cpu_stress"),
        fc1,
        fc2,
        th,
    )
    assert h2["status"] == "unknown"
    assert ev2 == []

    # history_reset occurs -> on_history_reset + history_reset=True MUST keep the same incident id
    detector.on_history_reset("pc1")
    fc3 = _forecast(idx + 6, pred_cpu=80.0)
    h3, ev3 = detector.evaluate(
        _minute(
            idx + 6,
            cpu_temp_c=82.0,
            cpu_temp_max_c=95.0,
            history_reset=True,
            stage="cpu_stress",
        ),
        None,
        fc3,
        th,
    )
    assert h3["status"] == "critical"
    assert len(ev3) == 1 and ev3[0]["id"] == evt_id and ev3[0]["status"] == "active"

    # Confirmed recovery below threshold -> resolves original incident id
    fc4 = _forecast(idx + 7, pred_cpu=60.0)
    h4, ev4 = detector.evaluate(
        _minute(idx + 7, cpu_temp_c=60.0, cpu_temp_max_c=63.0, stage="cooldown"),
        fc3,
        fc4,
        th,
    )
    assert h4["status"] == "normal"
    assert len(ev4) == 1 and ev4[0]["id"] == evt_id and ev4[0]["status"] == "resolved"
    assert ev4[0]["ended_at"] == _ts(idx + 7)
    assert detector.calibration("pc1", thresholds=th)["status"] == "calibrated"


def test_require_baseline_gates_calibration_until_t_base_fixed():
    detector = OverheatingDetector(require_baseline=True)
    th = _thresholds(t_base_cpu_c=None)

    # First 5 minutes before T_base is fixed must not count toward error pairs
    prev = _forecast(0, pred_cpu=42.0)
    detector.evaluate(_minute(0, cpu_temp_c=42.0, cpu_temp_base_c=None), None, prev, th)
    for i in range(1, 5):
        fc = _forecast(i, pred_cpu=42.0)
        detector.evaluate(_minute(i, cpu_temp_c=42.2, cpu_temp_base_c=None), prev, fc, th)
        prev = fc
    assert detector.calibration("pc1", thresholds=th)["pairs_collected"] == 0

    # Minute 5 fixes T_base (previous minute 4 did NOT have T_base, so pair 4->5 is skipped)
    th_base = _thresholds(t_base_cpu_c=42.0)
    fc5 = _forecast(5, pred_cpu=42.0)
    detector.evaluate(_minute(5, cpu_temp_c=42.3, cpu_temp_base_c=42.0), prev, fc5, th_base)
    assert detector.calibration("pc1", thresholds=th_base)["pairs_collected"] == 0
    prev = fc5

    # Next 5 pairs (6..10) all have T_base fixed at origin and target -> calibrated!
    for i in range(6, 11):
        fc = _forecast(i, pred_cpu=42.0)
        detector.evaluate(
            _minute(i, cpu_temp_c=42.0 + 0.1 * (i - 5), stage="normal", cpu_temp_base_c=42.0),
            prev,
            fc,
            th_base,
        )
        prev = fc
    cal = detector.calibration("pc1", thresholds=th_base)
    assert cal["status"] == "calibrated"
    assert cal["pairs_collected"] == 5
    assert cal["t_base_cpu_c"] == 42.0


def test_explicit_minute_none_t_base_ignores_thresholds_fallback():
    detector = OverheatingDetector(require_baseline=True)
    # Even if thresholds carries a late t_base_cpu_c, explicit cpu_temp_base_c=None on minute gates pair collection.
    th_late = _thresholds(t_base_cpu_c=42.0)
    prev = _forecast(0, pred_cpu=42.0)
    detector.evaluate(_minute(0, cpu_temp_c=42.0, cpu_temp_base_c=None), None, prev, th_late)
    fc1 = _forecast(1, pred_cpu=42.0)
    detector.evaluate(_minute(1, cpu_temp_c=42.2, cpu_temp_base_c=None), prev, fc1, th_late)
    assert detector.calibration("pc1", thresholds=th_late)["pairs_collected"] == 0


def test_knp_to_fallback_to_knp_uses_per_model_profile_and_resets_streak():
    detector = OverheatingDetector()
    th = _thresholds()
    # Calibrate knp_snn v1 to tight 0.0 deviation corridor (constant 0.5 error -> mu=0.5, s=0.0, dev=0.5)
    idx, prev, _ = _calibrate_detector(
        detector, [0.5, 0.5, 0.5, 0.5, 0.5], thresholds=th, model_version="v1"
    )
    assert detector.forecast_deviation("pc1", prev, thresholds=th) == 0.5

    # Build 2 KNP exceedances (streak = 2), then switch to persistence fallback.
    for step in (1, 2):
        cur = idx + step
        fc = _forecast(cur, pred_cpu=45.0, model_version="v1")
        h, ev = detector.evaluate(
            _minute(cur, cpu_temp_c=50.0, stage="poor_cooling"), prev, fc, th
        )
        assert h["status"] == "normal" and ev == []
        prev = fc

    # Minute idx+3: previous is KNP, current forecast falls back to persistence (is_fallback=True).
    # Note: current minute evaluates against KNP previous (3rd KNP exceedance -> opens dev_cpu),
    # OR let's keep minute idx+3 within corridor so fallback minutes start clean with no open incident:
    # Let's test no open incident first, then fallback exceedance must NOT open dev_cpu.
    detector2 = OverheatingDetector()
    idx2, prev2, _ = _calibrate_detector(
        detector2, [0.5, 0.5, 0.5, 0.5, 0.5], thresholds=th, model_version="v1"
    )
    # 2 KNP exceedances -> streak=2
    for step in (1, 2):
        cur = idx2 + step
        fc = _forecast(cur, pred_cpu=45.0, model_version="v1")
        detector2.evaluate(_minute(cur, cpu_temp_c=50.0, stage="poor_cooling"), prev2, fc, th)
        prev2 = fc
    # Current minute calm against KNP, but new forecast is fallback persistence -> display corridor None
    fb0 = _forecast(
        idx2 + 3, pred_cpu=50.0, model_name="persistence", model_version="1.0", is_fallback=True
    )
    detector2.evaluate(_minute(idx2 + 3, cpu_temp_c=45.5, stage="normal"), prev2, fb0, th)
    assert detector2.forecast_deviation("pc1", fb0, thresholds=th) is None
    prev2 = fb0

    # 4 consecutive minutes where previous is persistence fallback with +5.0°C error (> KNP's 0.5°C!).
    # Must NOT use KNP's 0.5°C corridor and must NOT trigger dev_cpu.
    for step in range(4, 8):
        cur = idx2 + step
        fb = _forecast(
            cur,
            pred_cpu=50.0,
            model_name="persistence",
            model_version="1.0",
            is_fallback=True,
        )
        h, ev = detector2.evaluate(
            _minute(cur, cpu_temp_c=55.0, stage="poor_cooling"), prev2, fb, th
        )
        assert h["status"] == "normal" and ev == []
        assert detector2.forecast_deviation("pc1", fb, thresholds=th) is None
        prev2 = fb

    # KNP recovers at idx2+8 (previous is still fallback -> streak stays 0; forecast is KNP -> bound restored)
    knp_rec = _forecast(idx2 + 8, pred_cpu=45.0, model_version="v1")
    h_rec, ev_rec = detector2.evaluate(
        _minute(idx2 + 8, cpu_temp_c=55.0, stage="poor_cooling"), prev2, knp_rec, th
    )
    assert h_rec["status"] == "normal" and ev_rec == []
    assert detector2.forecast_deviation("pc1", knp_rec, thresholds=th) == 0.5
    prev2 = knp_rec

    # Must need 3 fresh consecutive KNP exceedances (not 1!) to trigger dev_cpu.
    for step in (9, 10):
        cur = idx2 + step
        fc = _forecast(cur, pred_cpu=45.0, model_version="v1")
        h, ev = detector2.evaluate(
            _minute(cur, cpu_temp_c=50.0, stage="poor_cooling"), prev2, fc, th
        )
        assert h["status"] == "normal" and ev == []
        prev2 = fc
    fc_11 = _forecast(idx2 + 11, pred_cpu=45.0, model_version="v1")
    h_11, ev_11 = detector2.evaluate(
        _minute(idx2 + 11, cpu_temp_c=50.0, stage="poor_cooling"), prev2, fc_11, th
    )
    assert h_11["status"] == "warning" and h_11["reasons"] == ["dev_cpu"]
    assert ev_11[0]["metrics_snapshot"]["model_name"] == "knp_snn"
