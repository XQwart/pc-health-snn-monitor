"""Run from backend/ with `python -m tests.browser_replay`."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.constants import DEMO_RECORDING_ID  # noqa: E402
from app.main import create_app  # noqa: E402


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
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        final = _fetch_state(page, base_url)
        if final["state"] == "completed":
            return final
        assert final["state"] in ("paused", "running")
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


def _run_browser_flow(base_url: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.getenv("BROWSER_CHANNEL", "chrome")
        )
        page = browser.new_page()
        page.goto(base_url)
        page.get_by_label("Запись CSV для воспроизведения").select_option(
            DEMO_RECORDING_ID
        )
        page.get_by_label("Модель прогнозирования").select_option("persistence")
        page.get_by_label("Скорость воспроизведения").select_option("60")
        page.get_by_role("button", name="Replay").click()
        page.get_by_role("button", name="Пауза").click()
        assert _fetch_state(page, base_url)["state"] == "paused"
        page.get_by_role("button", name="Продолжить").click()
        final = _wait_replay_completed(page, base_url)
        assert final["speed"] == 60
        assert page.locator("[data-prediction-history]").count()
        assert final["forecast"]["model_name"] == "persistence"
        with page.expect_download() as download:
            page.get_by_title("Скачать отчёт JSON").click()
        report = json.loads(download.value.path().read_text("utf-8"))
        assert report["summary"]["minutes_total"] == len(report["telemetry_minutes"])
        assert page.request.get(f"{base_url}/api/v1/health").ok
        _verify_sse_snapshot(base_url)
        page.close()
        browser.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(create_app(uploads_dir=Path(tmp)), log_level="warning")
        )
        thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            daemon=True,
        )
        thread.start()
        try:
            _wait_for_server(server)
            _run_browser_flow(base_url)
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    main()
