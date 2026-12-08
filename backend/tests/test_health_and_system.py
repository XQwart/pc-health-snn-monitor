"""Tests for /health, /system/info, and /models endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.core.constants import DEMO_RECORDING_ID, LEGACY_DEMO_RECORDING_ID

from .support import (
    API_PREFIX,
    KNP_HYBRID_V2_VERSION,
    FakeKnpService,
    make_probe_class,
    open_test_app,
)


@pytest.mark.parametrize(
    ("probe_backend", "gpu_name", "extra_fields", "expected_backend"),
    [
        ("nvml", "NVIDIA RTX 4050", ("gpu_temp_c",), "nvml"),
        ("amdgpu", "AMD Radeon RX 7600", ("gpu_temp_c",), "amdgpu"),
        ("none", None, (), "none"),
    ],
)
async def test_health_reports_non_null_gpu_backend_and_online_knp(
    tmp_path: Path,
    probe_backend: str,
    gpu_name: str | None,
    extra_fields: tuple[str, ...],
    expected_backend: str,
) -> None:
    knp = FakeKnpService(online=True, model_version=KNP_HYBRID_V2_VERSION)
    probe_cls = make_probe_class(
        available=("cpu_temp_c", "cpu_util_pct", "mem_used_pct", *extra_fields),
        gpu_backend=probe_backend,
        device_payload={"type": "ноутбук", "gpu": gpu_name},
    )
    async with open_test_app(tmp_path, knp=knp, probe_factory=probe_cls) as (_, client):
        response = await client.get(f"{API_PREFIX}/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["knp_connected"] is True
        assert body["knp_status"] == "online"
        assert body["knp_latency_ms"] is not None
        assert body["active_model"] == "knp_snn"
        assert body["model_version"] == KNP_HYBRID_V2_VERSION
        assert body["live_sensors_available"] is True
        assert body["gpu_backend"] == expected_backend


async def test_health_and_models_degrade_when_knp_offline_or_malformed(
    tmp_path: Path,
) -> None:
    knp = FakeKnpService(online=True, malformed_health=True)
    probe_cls = make_probe_class(available=("cpu_util_pct",), gpu_backend="none")
    async with open_test_app(tmp_path, knp=knp, probe_factory=probe_cls) as (_, client):
        health = (await client.get(f"{API_PREFIX}/health")).json()
        assert health["status"] == "degraded"
        assert health["knp_connected"] is False
        assert health["knp_status"] == "offline"
        assert health["active_model"] == "persistence"
        assert health["model_version"] == "1.0"
        assert health["live_sensors_available"] is False
        assert health["gpu_backend"] == "none"

        models = (await client.get(f"{API_PREFIX}/models")).json()
        assert models["active_model"] == "persistence"
        by_id = {item["id"]: item for item in models["items"]}
        assert set(by_id) == {"knp_snn", "persistence"}
        assert by_id["knp_snn"]["available"] is False
        assert by_id["knp_snn"]["active"] is False
        assert by_id["persistence"]["available"] is True
        assert by_id["persistence"]["active"] is True


async def test_models_reflects_knp_hybrid_v2_when_online(tmp_path: Path) -> None:
    knp = FakeKnpService(online=True, model_version=KNP_HYBRID_V2_VERSION)
    async with open_test_app(tmp_path, knp=knp) as (_, client):
        response = await client.get(f"{API_PREFIX}/models")
        assert response.status_code == 200
        body = response.json()
        assert body["active_model"] == "knp_snn"
        by_id = {item["id"]: item for item in body["items"]}
        assert by_id["knp_snn"]["available"] is True
        assert by_id["knp_snn"]["active"] is True
        assert by_id["knp_snn"]["version"] == KNP_HYBRID_V2_VERSION
        assert by_id["knp_snn"]["endpoint"].endswith("/predict")
        assert by_id["persistence"]["available"] is True
        assert by_id["persistence"]["active"] is False
        assert by_id["persistence"]["version"] == "1.0"


async def test_health_and_models_sync_session_state_when_knp_toggles_after_startup(
    tmp_path: Path,
) -> None:
    knp = FakeKnpService(online=False, model_version=KNP_HYBRID_V2_VERSION)
    async with open_test_app(tmp_path, knp=knp) as (_, client):
        initial_state = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert initial_state["knp_connected"] is False
        assert initial_state["active_model"] == "persistence"
        assert initial_state["model_version"] == "1.0"

        knp.online = True
        health = (await client.get(f"{API_PREFIX}/health")).json()
        assert health["knp_connected"] is True
        assert health["active_model"] == "knp_snn"
        assert health["model_version"] == KNP_HYBRID_V2_VERSION

        synced_state = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert synced_state["knp_connected"] is True
        assert synced_state["active_model"] == "knp_snn"
        assert synced_state["model_version"] == KNP_HYBRID_V2_VERSION

        knp.online = False
        models = (await client.get(f"{API_PREFIX}/models")).json()
        assert models["active_model"] == "persistence"

        offline_state = (await client.get(f"{API_PREFIX}/session/state")).json()
        assert offline_state["knp_connected"] is False
        assert offline_state["active_model"] == "persistence"
        assert offline_state["model_version"] == "1.0"


async def test_system_info_lists_primary_demo_first_and_host_capabilities(
    tmp_path: Path,
) -> None:
    device_meta: dict[str, Any] = {
        "type": "ноутбук",
        "model": "GIGABYTE G6 MF",
        "cpu": "Intel Core i5-13500H",
        "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
        "ram_gb": 16.0,
        "os": "Linux",
        "kernel": "6.12",
    }
    probe_cls = make_probe_class(
        available=("cpu_temp_c", "cpu_util_pct", "mem_used_pct", "gpu_temp_c"),
        gpu_backend="nvml",
        admin_rights=True,
        device_payload=device_meta,
        thresholds={
            "cpu_warn_c": 82.0,
            "cpu_crit_c": 92.0,
            "gpu_warn_c": 81.0,
            "gpu_crit_c": 91.0,
            "gpu_power_limit_w": 60.0,
        },
    )
    async with open_test_app(tmp_path, probe_factory=probe_cls) as (_, client):
        response = await client.get(f"{API_PREFIX}/system/info")
        assert response.status_code == 200
        info = response.json()

        recordings = info["available_recordings"]
        assert len(recordings) >= 2
        assert recordings[0]["file_id"] == DEMO_RECORDING_ID
        assert recordings[0]["rows"] == 540
        assert recordings[0]["step_s"] == 1
        assert recordings[0]["has_meta"] is True
        assert recordings[0]["has_gpu"] is True

        legacy_index = next(
            idx
            for idx, rec in enumerate(recordings)
            if rec["file_id"] == LEGACY_DEMO_RECORDING_ID
        )
        assert legacy_index > 0
        assert recordings[legacy_index]["has_meta"] is False

        assert info["device"]["device_type"] == "ноутбук"
        assert info["device"]["gpu_backend"] == "nvml"
        assert info["device"]["admin_rights"] is True
        assert info["hardware_thresholds"]["cpu_warn_c"] == 82.0
        assert info["hardware_thresholds"]["cpu_crit_c"] == 92.0
        assert info["hardware_thresholds"]["gpu_crit_c"] == 91.0
        assert "cpu_temp_c" in info["fields_available"]
        assert set(info["supported_import_sources"]) >= {
            "auto",
            "unified",
            "hwinfo",
            "aida64",
            "glances",
            "nvidia_smi",
        }
