import json

import pytest
from fastapi.testclient import TestClient

from backend.app.core.constants import DEMO
from backend.app.main import create_app

from .support import API, EXAMPLES, upload, wait_state


def test_catalog_validates_uploads_and_restored_entries(tmp_path):
    csv_path = next((EXAMPLES / "converted" / "hwinfo_win").glob("*.csv"))
    content = csv_path.read_bytes()
    meta = json.loads(csv_path.with_suffix(".meta.json").read_text("utf-8"))
    meta["vendor_extension"] = {"version": 2}

    def submit(client, metadata):
        return client.post(
            API + "/session/upload",
            files={
                "file": ("sample.csv", content),
                "meta_file": ("sample.meta.json", json.dumps(metadata)),
            },
        )

    with TestClient(create_app(uploads=tmp_path)) as client:
        before = client.get(API + "/system/info").json()["available_recordings"]
        for field in ("name", "third_party_tool"):
            bad = {**meta, "recorder": {**meta["recorder"], field: []}}
            response = submit(client, bad)
            assert response.status_code == 422
            assert f"recorder.{field}" in response.json()["detail"]
            catalog = client.get(API + "/system/info")
            assert (
                catalog.status_code == 200
                and catalog.json()["available_recordings"] == before
            )
            assert not list(tmp_path.iterdir())
        valid = submit(client, meta)
        assert valid.status_code == 201
        valid_id = valid.json()["file_id"]
        plain = upload(client, csv_path)
        assert plain.status_code == 201
        plain_id = plain.json()["file_id"]

    # Simulate previously persisted entries, including a corrupt catalog filename.
    for key, filename, metadata in (
        ("upl_bad_sidecar", "sample.csv", bad),
        ("upl_bad_manifest", ["sample.csv"], meta),
    ):
        folder = tmp_path / key
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({"filename": filename}), "utf8"
        )
        (folder / "data.csv").write_bytes(content)
        (folder / "data.meta.json").write_text(json.dumps(metadata), "utf8")
    with TestClient(create_app(uploads=tmp_path)) as client:
        catalog = client.get(API + "/system/info")
        assert catalog.status_code == 200
        items = {
            item["file_id"]: item for item in catalog.json()["available_recordings"]
        }
        assert items[valid_id]["source_tool"] == meta["recorder"]["third_party_tool"]
        assert items[plain_id]["source_tool"] is None
        assert "upl_bad_manifest" not in items and "upl_bad_sidecar" not in items


@pytest.mark.parametrize("source", ["hwinfo", "aida64"])
def test_import_raw_and_converted(client, source):
    path = next((EXAMPLES / "raw").glob(source + "*.csv"))
    for csv_path in (
        path,
        next((EXAMPLES / "converted" / (source + "_win")).glob("*.csv")),
    ):
        response = upload(client, csv_path, device_id="pc2", source=source)
        assert response.status_code == 201, response.text
        info = response.json()
        assert info["adapter_name"] == (source if path == csv_path else "unified")
        assert info["rows_written"] > 0
        assert info["file_id"] in [
            r["file_id"]
            for r in client.get(API + "/system/info").json()["available_recordings"]
        ]


def test_validation_and_metadata(client):
    header, row = DEMO.read_bytes().splitlines()[:2]
    for content in (b"not,csv", header, header + b"\n" + row.replace(b"39.6", b"NaN")):
        r = client.post(
            API + "/session/upload",
            files={"file": ("a.csv", content)},
            data={"source": "unified"},
        )
        assert r.status_code == 422
    r = client.post(
        API + "/session/upload",
        files={
            "file": ("a.csv", header + b"\n" + row),
            "meta_file": (
                "a.json",
                b'{"format_version":"1.0","step_s":60,"fields_available":[]}',
            ),
        },
    )
    assert r.status_code == 422 and "step_s" in r.text
    assert (
        client.patch(
            API + "/thresholds", json={"cpu_warn_c": 90, "cpu_crit_c": 80}
        ).status_code
        == 400
    )
    assert (
        client.patch(API + "/thresholds", json={"consecutive_minutes": 5}).json()[
            "consecutive_minutes"
        ]
        == 5
    )


def test_size_limit_and_restart(tmp_path):
    data = b"\n".join(DEMO.read_bytes().splitlines()[:3])
    with TestClient(create_app(uploads=tmp_path, max_upload_bytes=1000)) as client:
        for size in (1100, 100000):
            result = client.post(
                API + "/session/upload", files={"file": ("a.csv", b"a" * size)}
            )
            assert result.status_code == 413
        response = client.post(
            API + "/session/upload", files={"file": ("../input.csv", data)}
        )
        assert response.status_code == 201, response.text
        key = response.json()["file_id"]
        assert response.json()["filename"] == "input.csv"
    with TestClient(create_app(uploads=tmp_path)) as client:
        response = client.post(
            API + "/session/start-replay",
            json={"file_id": key, "speed": 120, "model": "persistence"},
        )
        assert response.json()["mode"] == "uploaded"
        assert wait_state(client, "completed")["progress"]["current_row"] == 2


@pytest.mark.parametrize(
    ("seconds", "step", "status"),
    [(120, 1, 201), (120, None, 422), (1, None, 201), (1, 60, 422)],
)
def test_declared_step_overrides_spacing(client, seconds, step, status):
    path = next((EXAMPLES / "converted" / "hwinfo_win").glob("*.csv"))
    meta = json.loads(path.with_suffix(".meta.json").read_text("utf8"))
    header, row = path.read_bytes().splitlines()[:2]
    values = row.split(b",", 1)[1]
    end = b"00:02:00" if seconds == 120 else b"00:00:01"
    content = b"\n".join(
        (
            header,
            b"2026-01-01T00:00:00Z," + values,
            b"2026-01-01T" + end + b"Z," + values,
        )
    )
    if step is None:
        meta.pop("step_s")
    else:
        meta["step_s"] = step
    result = client.post(
        API + "/session/upload",
        files={"file": ("a.csv", content), "meta_file": ("a.json", json.dumps(meta))},
    )
    assert result.status_code == status, result.text


def test_competing_start_discards_staged_upload(client, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from backend.app.services import import_service

    entered, release = Event(), Event()
    convert = import_service.convert

    def delayed(*args):
        recording = convert(*args)
        entered.set()
        assert release.wait(10)
        return recording

    monkeypatch.setattr(import_service, "convert", delayed)
    before = client.get(API + "/system/info").json()["available_recordings"]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(upload, client, DEMO, auto_start="true")
        try:
            assert entered.wait(10)
            replay = client.post(
                API + "/session/start-replay",
                json={"file_id": "rec_pc2_demo_20261107", "model": "persistence"},
            )
            assert replay.status_code == 200
        finally:
            release.set()
        assert future.result().status_code == 409
    assert client.get(API + "/system/info").json()["available_recordings"] == before
    assert not list(tmp_path.iterdir())
    assert upload(client, DEMO).status_code == 201
