"""Joint Gain for PC minute telemetry. Stateful Memory and native KNP CPU readout."""

import os
from contextlib import asynccontextmanager
from copy import copy
from datetime import timedelta, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from altai_hardware import load_altai_spec, run_knp_altai_network
from fastapi import FastAPI, HTTPException
from inference_server import DeviceRequest, PredictRequest
from predict_m100_three import Predictor

MODEL = {"model_name": "knp_snn", "model_version": "joint_gain-m100-three"}
MINUTE = timedelta(minutes=1)


class JointGain:
    def __init__(self, path):
        self.graph = load_altai_spec(path / "graph.npz")
        self.prototype = Predictor(path)
        self.lock = Lock()
        self.devices = {}
        self.readout(np.zeros(12, dtype=bool))

    def readout(self, spikes):
        # The published graph consumes ten ticks and one reset pulse.
        inputs = np.zeros((11, self.graph.n_inputs), dtype=np.uint8)
        inputs[:10, :12] = spikes
        inputs[10, 12:] = 1
        winner = run_knp_altai_network(self.graph, inputs)[9]
        expected = self.prototype.lookup[spikes @ (1 << np.arange(12))]
        if winner.sum() != 1 or winner.argmax() != expected:
            raise RuntimeError("KNP decision disagrees with exported Joint Gain")
        return int(winner.argmax())

    def predict(self, body):
        device = body.device_id
        stamp = body.timestamp.astimezone(timezone.utc)
        f = body.features
        values = (f.cpu_temp_c, f.cpu_util_pct, f.mem_used_pct)
        with self.lock:
            prev = None if body.history_reset else self.devices.get(device)
            if prev and stamp <= prev[0]:
                if stamp == prev[0] and values == prev[1]:
                    return prev[3]
                raise HTTPException(409, "Timestamp must advance or history must reset")
            started = perf_counter()
            if prev and stamp - prev[0] == MINUTE:
                state = copy(prev[2])
                state.v = state.v.copy()
            else:
                state = copy(self.prototype)
                state.reset()
            label = self.readout(state.update_memory(*values))
            result = dict(
                **MODEL,
                device_id=device,
                timestamp=stamp,
                target_timestamp=stamp + MINUTE,
                heating_class=label,
                pred_cpu_temp_c=None,
                pred_gpu_temp_c=None,
                inference_ms=(perf_counter() - started) * 1000,
            )
            self.devices[device] = stamp, values, state, result
            return result


@asynccontextmanager
async def lifespan(app):
    app.state.model = JointGain(Path(os.environ["KNP_MODEL_DIR"]))
    yield


app = FastAPI(title="Joint Gain · KNP CPU", lifespan=lifespan)


@app.get("/health")
def health():
    return dict(**MODEL, ready=True, status="ok", runtime="KNP CPU")


@app.post("/predict")
def predict(body: PredictRequest):
    return app.state.model.predict(body)


@app.post("/reset")
def reset(body: DeviceRequest):
    model = app.state.model
    with model.lock:
        model.devices.pop(body.device_id, None)
    return {"status": "ok", "device_id": body.device_id}
