import time

import pytest

from backend.app.core.constants import ROOT

API = "/api/v1"
EXAMPLES = ROOT / "packages/telemetry_importer/examples"


def upload(client, path, **form):
    return client.post(
        API + "/session/upload",
        files={"file": (path.name, path.read_bytes())},
        data=form,
    )


def wait_state(c, expected, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = c.get(API + "/session/state").json()
        if state["state"] == expected:
            return state
        time.sleep(0.025)
    pytest.fail(str(state))


class FakeProbe:
    available = ("cpu_temp_c", "cpu_util_pct", "mem_used_pct")
    admin_rights = False
    gpu_backend = "none"

    def __init__(self, *, gpu_backend):
        assert gpu_backend == "none"
        self.thresholds = {"gpu_power_limit_w": None}
        self.closed = False

    def device(self):
        return {"type": "ПК"}

    def settle_gpu(self, clock, stopped):
        return None

    def prime(self):
        pass

    def poll(self):
        return {"cpu_temp_c": 51, "cpu_util_pct": float("nan"), "mem_used_pct": 40}

    def close(self):
        self.closed = True
