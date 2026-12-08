"""HTTP inference for the M100 CPU hybrid v2 export."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, FiniteFloat, StringConstraints

from altai_hardware import AltAINetworkSpec, load_altai_spec, run_knp_altai_network
from m100_hybrid_inputs import CpuWindowHistory

FEATURES = ("cpu_temp_rel_c", "cpu_util_pct", "mem_used_pct")
TARGET = "cpu_temp_c"
HORIZON = timedelta(minutes=1)
MODEL_NAME = "knp_snn"
DEFAULT_VERSION = "snn-m100-apr2022-hybrid-v2"
DeviceId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Runner = Callable[[AltAINetworkSpec, np.ndarray], np.ndarray]
log = logging.getLogger("uvicorn.error")


class CpuFeatures(BaseModel):
    cpu_temp_c: FiniteFloat
    cpu_temp_rel_c: FiniteFloat | None = None
    cpu_util_pct: FiniteFloat | None = None
    mem_used_pct: FiniteFloat | None = None


class DeviceRequest(BaseModel):
    device_id: DeviceId


class PredictRequest(DeviceRequest):
    timestamp: AwareDatetime
    features: CpuFeatures
    history_reset: bool = False


class Prediction(BaseModel):
    device_id: str
    timestamp: datetime
    target_timestamp: datetime
    pred_cpu_temp_c: float
    pred_gpu_temp_c: None = None
    model_name: Literal["knp_snn"] = MODEL_NAME
    model_version: str
    inference_ms: float


@dataclass(frozen=True)
class _LastMinute:
    features: dict[str, float | None]
    cpu_temp_c: float
    prediction: Prediction
    window: CpuWindowHistory


class CpuInference:
    def __init__(self, model_dir: Path, model_version: str, runner: Runner) -> None:
        self.model_version = model_version
        self._runner = runner
        self._lock = Lock()
        self._last: dict[str, _LastMinute] = {}

        def metadata(name: str) -> dict:
            return json.loads((model_dir / name).read_text(encoding="utf-8"))

        run = metadata("run.json")
        if (
            run.get("branch") != "m100_cpu_hybrid_v2"
            or tuple(run.get("input_features", ())) != FEATURES
            or run.get("target") != TARGET
            or run.get("horizon_minutes") != 1
        ):
            raise ValueError("Expected an M100 CPU hybrid v2 export from train_m100_hybrid_v2.py")
        self._baselines = {device: float(value) for device, value in run["cpu_t_base_c"].items()}
        if not all(map(math.isfinite, self._baselines.values())):
            raise ValueError("Non-finite CPU baselines in run.json")

        self._window = run["window"]
        if not isinstance(self._window, int) or self._window < 15:
            raise ValueError("Expected a hybrid v2 window of at least 15 minutes")
        self._d_scale = self._normalization_vector(run, "d_scale", positive=True)
        self._fill = self._normalization_vector(run, "fill")
        self._level_scale = self._normalization_vector(run, "level_scale", positive=True)
        self._thresholds = np.asarray(run["host_spike_thresholds"], dtype=np.float32)
        if (
            self._thresholds.ndim != 1
            or not self._thresholds.size
            or not np.isfinite(self._thresholds).all()
            or np.any(np.diff(self._thresholds) <= 0)
        ):
            raise ValueError("Invalid host spike thresholds")

        self._spec = load_altai_spec(model_dir / "altai_spec.npz")
        with np.load(model_dir / "hybrid_host_meta.npz", allow_pickle=False) as archive:
            self._decoder = np.asarray(archive["dec_weights"], dtype=np.float64)
        outputs = self._spec.population(self._spec.output_pop).n_neurons
        self._host_features, remainder = divmod(self._spec.n_inputs, len(FEATURES) * self._thresholds.size)
        if (
            remainder
            or not self._host_features
            or self._decoder.shape != (outputs,)
            or not np.isfinite(self._decoder).all()
            or len(self._spec.populations) != 1
            or not self._spec.populations[0].do_not_save
            or any(projection.src_pop != "input" for projection in self._spec.projections)
        ):
            raise ValueError("Incompatible host encoder, stateless core or decoder in the export")

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._host = ort.InferenceSession(
            str(model_dir / "hybrid_host.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        # Fail startup if the mounted export cannot run end to end.
        empty = CpuWindowHistory.advance(None, [None] * len(FEATURES), self._fill, self._window)
        self._predict_delta(empty)

    @staticmethod
    def _normalization_vector(run: dict, key: str, *, positive: bool = False) -> np.ndarray:
        values = np.asarray(run[key], dtype=np.float32)
        if values.shape != (len(FEATURES),) or not np.isfinite(values).all() or (positive and np.any(values <= 0)):
            raise ValueError(f"Invalid {key} in run.json")
        return values

    def _predict_delta(self, window: CpuWindowHistory) -> float:
        inputs = window.as_input(self._d_scale, self._level_scale)
        raw = self._host.run(["host_features"], {"window_inputs": inputs})[0]
        if raw.shape != (1, len(FEATURES), self._host_features) or not np.isfinite(raw).all():
            raise RuntimeError("Unexpected output from the ONNX host encoder")
        spikes = (raw[..., None] >= self._thresholds).reshape(1, -1)
        output = self._runner(self._spec, spikes)
        if output.shape != (1, self._decoder.size):
            raise RuntimeError("Unexpected output shape from KNP")
        delta = float(output[0] @ self._decoder)
        if not math.isfinite(delta):
            raise RuntimeError("Non-finite prediction from KNP model")
        return delta

    def predict(self, request: PredictRequest) -> Prediction:
        timestamp = request.timestamp.astimezone(timezone.utc)
        values = {name: getattr(request.features, name) for name in FEATURES}
        cpu_temp = request.features.cpu_temp_c
        if values["cpu_temp_rel_c"] is None and request.device_id in self._baselines:
            values["cpu_temp_rel_c"] = cpu_temp - self._baselines[request.device_id]

        # One KNP execution at a time; commit history only on successful prediction.
        with self._lock:
            last = None if request.history_reset else self._last.get(request.device_id)
            if last is not None and timestamp <= last.prediction.timestamp:
                if (
                    timestamp == last.prediction.timestamp
                    and cpu_temp == last.cpu_temp_c
                    and values == last.features
                ):
                    return last.prediction
                raise HTTPException(409, "Timestamp must advance, or reset the device history")

            started = perf_counter()
            contiguous = last is not None and timestamp - last.prediction.timestamp == HORIZON
            window = CpuWindowHistory.advance(
                last.window if contiguous else None,
                [values[name] for name in FEATURES],
                self._fill,
                self._window,
            )
            temperature = cpu_temp + self._predict_delta(window)
            if not math.isfinite(temperature):
                raise RuntimeError("Non-finite CPU temperature prediction")

            prediction = Prediction(
                device_id=request.device_id,
                timestamp=timestamp,
                target_timestamp=timestamp + HORIZON,
                pred_cpu_temp_c=temperature,
                model_version=self.model_version,
                inference_ms=(perf_counter() - started) * 1000,
            )
            self._last[request.device_id] = _LastMinute(values, cpu_temp, prediction, window)
            return prediction

    def reset(self, device_id: str) -> None:
        with self._lock:
            self._last.pop(device_id, None)


def create_app(
    model_dir: Path,
    model_version: str = DEFAULT_VERSION,
    runner: Runner = run_knp_altai_network,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.inference = CpuInference(model_dir, model_version, runner)
        except Exception as exc:
            raise RuntimeError(f"Cannot initialize the KNP CPU hybrid v2 model from {model_dir}") from exc
        yield

    app = FastAPI(title="KNP CPU Inference", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_name": MODEL_NAME, "model_version": model_version, "ready": True}

    @app.post("/predict")
    def predict(body: PredictRequest, request: Request) -> Prediction:
        try:
            return request.app.state.inference.predict(body)
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("KNP inference failed")
            raise HTTPException(503, "KNP inference failed") from exc

    @app.post("/reset")
    def reset(body: DeviceRequest, request: Request) -> dict:
        request.app.state.inference.reset(body.device_id)
        return {"status": "ok", "device_id": body.device_id}

    return app


app = create_app(
    Path(os.getenv("KNP_MODEL_DIR", "/model")),
    os.getenv("KNP_MODEL_VERSION", DEFAULT_VERSION),
)
