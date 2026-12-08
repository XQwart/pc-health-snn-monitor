"""Run from backend/ with `python -m tests.browser_replay`."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from app.core.constants import DEMO_RECORDING_ID
from app.main import create_app

from .support import (
    FakeKnpService,
    build_minute_series_csv,
    make_probe_class,
    make_test_config,
)


def _wait_for_server(server: uvicorn.Server, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)


def _fetch_state(page: Any, base_url: str) -> dict[str, Any]:
    return dict(page.request.get(f"{base_url}/api/v1/session/state").json())


def _wait_replay_completed(
    page: Any,
    base_url: str,
    timeout_s: float = 100.0,
    *,
    previous_session_id: str | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        final = _fetch_state(page, base_url)
        if final["session_id"] != previous_session_id:
            if final["state"] == "completed":
                return final
            assert final["state"] in ("paused", "running"), final
        assert time.monotonic() < deadline, final
        page.wait_for_timeout(250)


def _verify_sse_snapshot(base_url: str) -> None:
    with httpx.stream(
        "GET", f"{base_url}/api/v1/stream/telemetry?history_limit=2"
    ) as stream:
        lines = stream.iter_lines()
        assert next(lines) == "event: snapshot"
        snapshot = json.loads(next(lines).removeprefix("data: "))
        assert len(snapshot["payload"]["history"]) == 2


def _verify_browser_sse(browser: Any, base_url: str) -> None:
    from playwright.sync_api import expect

    page = browser.new_page()
    try:
        page.add_init_script("window.WebSocket = undefined")
        page.goto(base_url)
        expect(page.get_by_text("SSE подключён", exact=True)).to_be_visible()
        expect(page.locator("[data-prediction-history]")).to_be_attached()
    finally:
        page.close()


def _verify_upload_and_fallback(page: Any, base_url: str, knp: FakeKnpService) -> None:
    from playwright.sync_api import expect

    model = page.get_by_label("Модель прогнозирования")
    model.select_option("persistence")
    page.locator('input[type="file"]').set_input_files({
        "name": "upload.csv",
        "mimeType": "text/csv",
        "buffer": build_minute_series_csv([52, 53, 54]),
    })
    expect(
        page.get_by_text("Источник: upload.csv (локальный FastAPI-сервер)")
    ).to_be_visible()
    uploaded = _wait_replay_completed(page, base_url)
    assert uploaded["mode"] == "uploaded"
    assert uploaded["speed"] == 120
    assert uploaded["forecast"]["model_name"] == "persistence"
    assert not uploaded["forecast"]["is_fallback"]
    expect(page.get_by_text("Модель: Persistence", exact=True)).to_be_visible()

    knp.online = False
    page.get_by_label("Запись CSV для воспроизведения").select_option(
        DEMO_RECORDING_ID
    )
    model.select_option("auto")
    page.get_by_role("button", name="Replay").click()
    fallback = _wait_replay_completed(
        page, base_url, previous_session_id=uploaded["session_id"]
    )
    assert fallback["forecast"]["is_fallback"]
    expect(
        page.get_by_text("Модель: Persistence (резерв)", exact=True)
    ).to_be_visible()
    expect(page.get_by_text("KNP недоступен", exact=True)).to_be_visible()


def _run_browser_flow(base_url: str, knp: FakeKnpService) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.getenv("BROWSER_CHANNEL", "chrome")
        )
        page = browser.new_page()
        page.goto(base_url)
        page.get_by_label("Запись CSV для воспроизведения").select_option(
            DEMO_RECORDING_ID
        )
        model = page.get_by_label("Модель прогнозирования")
        speed = page.get_by_label("Скорость воспроизведения")
        replay = page.get_by_role("button", name="Replay")
        expect(page.get_by_text("KNP доступен", exact=True)).to_be_visible()
        model.select_option("knp_snn")
        speed.select_option("60")
        replay.click()
        page.get_by_role("button", name="Пауза").click()
        assert _fetch_state(page, base_url)["state"] == "paused"
        expect(replay).to_be_disabled()
        expect(model).to_be_disabled()
        speed.select_option("120")
        expect(speed).to_be_enabled()
        assert _fetch_state(page, base_url)["speed"] == 120
        page.get_by_role("button", name="Продолжить").click()
        final = _wait_replay_completed(page, base_url)
        assert final["forecast"]["model_name"] == "knp_snn"
        expect(page.locator("[data-prediction-history]")).to_be_attached()
        expect(page.get_by_text("Модель: KNP SNN", exact=True)).to_be_visible()
        with page.expect_download() as download:
            page.get_by_title("Скачать отчёт JSON").click()
        report = json.loads(download.value.path().read_text("utf-8"))
        assert report["summary"]["minutes_total"] == len(report["telemetry_minutes"])
        assert page.request.get(f"{base_url}/api/v1/health").ok
        _verify_sse_snapshot(base_url)
        _verify_browser_sse(browser, base_url)
        _verify_upload_and_fallback(page, base_url, knp)

        page.get_by_role("button", name="Живые датчики").click()
        expect(speed).to_be_disabled()
        assert _fetch_state(page, base_url)["mode"] == "live"
        page.get_by_role("button", name="Сброс").click()
        expect(page.locator("[data-prediction-history]")).to_have_count(0)
        expect(speed).to_be_enabled()
        page.close()
        browser.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        knp = FakeKnpService()
        knp_client = knp.make_client()
        app = create_app(
            config=make_test_config(Path(tmp)),
            probe_factory=make_probe_class(),
            knp_http_client=knp_client,
        )
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning")
        )
        thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            daemon=True,
        )
        thread.start()
        try:
            _wait_for_server(server)
            _run_browser_flow(base_url, knp)
        finally:
            server.should_exit = True
            thread.join(10)
            try:
                asyncio.run(knp_client.aclose())
            finally:
                logging.shutdown()


if __name__ == "__main__":
    main()
