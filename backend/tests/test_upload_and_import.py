"""Tests for telemetry uploads, third-party conversion, validation, and rollback."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from app.core.constants import DEMO_RECORDING_ID

from .support import (
    API_PREFIX,
    CONVERTED_EXAMPLES_DIR,
    PRIMARY_DEMO_CSV,
    RAW_EXAMPLES_DIR,
    build_minute_series_csv,
    open_test_app,
    wait_for_state,
)


async def test_upload_glances_with_nvidia_smi_returns_serialized_issues(
    async_client: httpx.AsyncClient,
) -> None:
    glances_path = RAW_EXAMPLES_DIR / "glances_pc2_live.csv"
    nvidia_path = RAW_EXAMPLES_DIR / "nvidia_smi_pc2_live.csv"

    response = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={
            "file": (glances_path.name, glances_path.read_bytes()),
            "enrich_gpu_file": (nvidia_path.name, nvidia_path.read_bytes()),
        },
        data={"source": "glances", "device_id": "pc2"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["adapter_name"] == "glances"
    assert body["device_id"] == "pc2"
    assert body["has_gpu"] is True
    assert body["rows_written"] > 0
    assert len(body["issues"]) > 0
    for issue in body["issues"]:
        assert isinstance(issue["severity"], str)
        assert isinstance(issue["code"], str)
        assert isinstance(issue["message"], str)


@pytest.mark.parametrize("source", ["hwinfo", "aida64"])
async def test_upload_hwinfo_and_aida64_raw_and_converted(
    async_client: httpx.AsyncClient,
    source: str,
) -> None:
    raw_path = next(RAW_EXAMPLES_DIR.glob(f"{source}*.csv"))
    converted_path = next((CONVERTED_EXAMPLES_DIR / f"{source}_win").glob("*.csv"))

    cases = (
        (raw_path, source, source),
        (converted_path, "auto", "unified"),
    )
    for path, upload_source, expected_adapter in cases:
        response = await async_client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": (path.name, path.read_bytes())},
            data={"source": upload_source, "device_id": "pc2"},
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["adapter_name"] == expected_adapter
        assert body["rows_written"] > 0
        catalog_ids = [
            item["file_id"]
            for item in (await async_client.get(f"{API_PREFIX}/system/info")).json()[
                "available_recordings"
            ]
        ]
        assert body["file_id"] in catalog_ids


async def test_upload_explicit_source_is_not_bypassed_by_unified_header(
    async_client: httpx.AsyncClient,
) -> None:
    unified_csv = build_minute_series_csv([48.0, 49.0, 50.0], step_s=60)

    rejected = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={"file": ("unified.csv", unified_csv)},
        data={"source": "glances", "device_id": "pc2"},
    )
    assert rejected.status_code == 422
    rejected_body = rejected.json()
    assert isinstance(rejected_body["detail"], str)
    assert isinstance(rejected_body["issues"], list)

    auto_ok = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={"file": ("unified.csv", unified_csv)},
        data={"source": "auto", "device_id": "pc2"},
    )
    assert auto_ok.status_code == 201
    assert auto_ok.json()["adapter_name"] == "unified"


async def test_upload_unified_step_1_step_60_and_meta_validation(
    async_client: httpx.AsyncClient,
) -> None:
    csv_1s = build_minute_series_csv([48.0, 49.0, 50.0], step_s=1)
    csv_60s = build_minute_series_csv([48.0, 49.0, 50.0], step_s=60)

    r1 = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={"file": ("one_sec.csv", csv_1s)},
        data={"source": "unified"},
    )
    assert r1.status_code == 201
    assert r1.json()["step_s"] == 1

    r60 = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={"file": ("one_min.csv", csv_60s)},
        data={"source": "unified"},
    )
    assert r60.status_code == 201
    assert r60.json()["step_s"] == 60

    hw_csv = next((CONVERTED_EXAMPLES_DIR / "hwinfo_win").glob("*.csv"))
    meta = json.loads(hw_csv.with_suffix(".meta.json").read_text("utf-8"))
    meta["vendor_extension"] = {"extra": True}

    bad_meta = {**meta, "recorder": {**meta["recorder"], "name": []}}
    rejected = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={
            "file": ("sample.csv", hw_csv.read_bytes()),
            "meta_file": ("sample.meta.json", json.dumps(bad_meta)),
        },
    )
    assert rejected.status_code == 422
    assert rejected.json()["issues"] == []

    accepted = await async_client.post(
        f"{API_PREFIX}/session/upload",
        files={
            "file": ("sample.csv", hw_csv.read_bytes()),
            "meta_file": ("sample.meta.json", json.dumps(meta)),
        },
    )
    assert accepted.status_code == 201


async def test_upload_auto_start_and_rollback_on_active_session(
    tmp_path: Path,
) -> None:
    csv_bytes = build_minute_series_csv([49.0, 50.0, 51.0], step_s=60)
    async with open_test_app(tmp_path) as (app, client):
        started = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("auto.csv", csv_bytes)},
            data={"source": "unified", "auto_start": "true", "speed": "120"},
        )
        assert started.status_code == 201
        assert started.json()["session"] is not None
        assert started.json()["session"]["mode"] == "uploaded"
        await wait_for_state(app, "completed", timeout_s=5.0)

        replay = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": DEMO_RECORDING_ID,
                "speed": 10.0,
                "model": "persistence",
            },
        )
        assert replay.status_code == 200
        before_ids = {
            item["file_id"]
            for item in (await client.get(f"{API_PREFIX}/system/info")).json()[
                "available_recordings"
            ]
        }
        before_files = set((tmp_path / "uploads").iterdir())

        conflict = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("blocked.csv", csv_bytes)},
            data={"source": "unified", "auto_start": "true"},
        )
        assert conflict.status_code == 409
        after_ids = {
            item["file_id"]
            for item in (await client.get(f"{API_PREFIX}/system/info")).json()[
                "available_recordings"
            ]
        }
        assert after_ids == before_ids
        assert set((tmp_path / "uploads").iterdir()) == before_files

        await client.post(f"{API_PREFIX}/session/stop")


async def test_upload_error_cases_empty_chunked_oversized_device_id_corrupt(
    tmp_path: Path,
) -> None:
    async with open_test_app(tmp_path, max_upload_bytes=1000) as (_, client):
        empty = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("empty.csv", b"")},
        )
        assert empty.status_code == 400

        boundary = "emptyboundary123"
        raw_multipart = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="chunk.csv"\r\n'
            "Content-Type: text/csv\r\n\r\n"
            f"\r\n--{boundary}--\r\n"
        ).encode()

        async def _chunked_body() -> AsyncIterator[bytes]:
            yield raw_multipart[:32]
            yield raw_multipart[32:]

        chunked_empty = await client.post(
            f"{API_PREFIX}/session/upload",
            content=_chunked_body(),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert chunked_empty.status_code == 400

        for payload_size in (1100, 100_000):
            oversized = await client.post(
                f"{API_PREFIX}/session/upload",
                files={"file": ("big.csv", b"a" * payload_size)},
            )
            assert oversized.status_code == 413

        bad_device = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("ok.csv", b"a,b\n1,2\n")},
            data={"device_id": "invalid_pc"},
        )
        assert bad_device.status_code == 400

        bad_hw_bytes = b"Date,Time,Foo\n01.01.2026,00:00:00,1\n"
        corrupt_hw = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("bad_hw.csv", bad_hw_bytes)},
            data={"source": "hwinfo", "device_id": "pc2"},
        )
        assert corrupt_hw.status_code == 422
        corrupt_body = corrupt_hw.json()
        assert isinstance(corrupt_body["detail"], str)
        assert isinstance(corrupt_body["issues"], list)
        assert len(corrupt_body["issues"]) > 0

        corrupt_auto = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("corrupt_auto.csv", b"colA,colB\nfoo,bar\n")},
            data={"source": "auto"},
        )
        assert corrupt_auto.status_code == 422
        assert corrupt_auto.json()["issues"] == []

        bad_unified_header = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("bad_header.csv", b"colA,colB\nfoo,bar\n")},
            data={"source": "unified"},
        )
        assert bad_unified_header.status_code == 422
        assert bad_unified_header.json()["issues"] == []

        header, row = PRIMARY_DEMO_CSV.read_bytes().splitlines()[:2]
        nan_csv = header + b"\n" + row.replace(b"47.5", b"NaN")
        corrupt_unified = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("nan.csv", nan_csv)},
            data={"source": "unified"},
        )
        assert corrupt_unified.status_code == 422
        assert corrupt_unified.json()["issues"] == []


async def test_reupload_same_filename_generates_unique_ids_and_persists(
    tmp_path: Path,
) -> None:
    csv_a = build_minute_series_csv([45.0, 46.0], step_s=60)
    csv_b = build_minute_series_csv([55.0, 56.0, 57.0], step_s=60)

    async with open_test_app(tmp_path) as (_, client):
        first = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("../shared.csv", csv_a)},
            data={"source": "unified"},
        )
        second = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("shared.csv", csv_b)},
            data={"source": "unified"},
        )
        assert first.status_code == 201
        assert second.status_code == 201
        id_a = first.json()["file_id"]
        id_b = second.json()["file_id"]
        assert id_a != id_b
        assert first.json()["filename"] == "shared.csv"
        assert first.json()["rows_written"] == 2
        assert second.json()["rows_written"] == 3

    corrupt_dir = tmp_path / "uploads" / "upl_corrupt_entry"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "manifest.json").write_text('{"filename": ["bad"]}', "utf-8")
    (corrupt_dir / "data.csv").write_bytes(csv_a)

    async with open_test_app(tmp_path) as (_, client):
        recordings = {
            item["file_id"]: item
            for item in (await client.get(f"{API_PREFIX}/system/info")).json()[
                "available_recordings"
            ]
        }
        assert id_a in recordings and recordings[id_a]["rows"] == 2
        assert id_b in recordings and recordings[id_b]["rows"] == 3
        assert "upl_corrupt_entry" not in recordings
