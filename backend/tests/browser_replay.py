"""Run from the repository root with python -m backend.tests.browser_replay."""

import json
import os
import socket
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright
from realtime_features import MinuteFeatureProcessor, ProcessorConfig

from backend.app.core.constants import DEMO
from backend.app.main import create_app


def main():
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(create_app(uploads=Path(tmp)), log_level="warning")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    channel=os.getenv("BROWSER_CHANNEL", "chrome")
                )
                page = browser.new_page()
                deadline = time.monotonic() + 10
                while not server.started and time.monotonic() < deadline:
                    time.sleep(0.05)
                page.goto(url)
                page.get_by_label("Запись CSV для воспроизведения").select_option(
                    "rec_pc2_demo_20261107"
                )
                page.get_by_label("Модель прогнозирования").select_option("persistence")
                page.get_by_label("Скорость воспроизведения").select_option("60")
                page.get_by_role("button", name="Replay").click()
                page.get_by_role("button", name="Пауза").click()
                state = lambda: page.request.get(url + "/api/v1/session/state").json()
                assert state()["state"] == "paused"
                page.get_by_role("button", name="Продолжить").click()
                deadline = time.monotonic() + 100
                while (final := state())["state"] != "completed":
                    assert (
                        final["state"] in ("paused", "running")
                        and time.monotonic() < deadline
                    ), final
                    page.wait_for_timeout(250)
                assert final["speed"] == 60
                assert page.locator("[data-prediction-history]").count()
                assert final["forecast"]["model_name"] == "persistence"
                with page.expect_download() as download:
                    page.get_by_title("Скачать отчёт JSON").click()
                report = json.loads(download.value.path().read_text("utf8"))
                import csv

                processor = MinuteFeatureProcessor(
                    ProcessorConfig(enable_online_baseline_fallback=True)
                )
                with DEMO.open() as f:
                    expected = (
                        list(processor.push_many(csv.DictReader(f))) + processor.flush()
                    )
                assert len(expected) == len(report["telemetry_minutes"])
                for point, minute in zip(report["telemetry_minutes"], expected):
                    assert all(point[k] == v for k, v in minute.to_dict().items())
                assert page.request.get(url + "/api/v1/health").ok
                print(
                    f"{final['progress']['current_row']} ticks, {len(expected)} matching minutes, {download.value.suggested_filename}"
                )
                import httpx

                with httpx.stream(
                    "GET", url + "/api/v1/stream/telemetry?history_limit=2"
                ) as stream:
                    lines = stream.iter_lines()
                    assert next(lines) == "event: snapshot"
                    snapshot = json.loads(next(lines).removeprefix("data: "))
                    assert len(snapshot["payload"]["history"]) == 2
                page.close()
                browser.close()
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    main()
