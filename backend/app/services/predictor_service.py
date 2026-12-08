"""Backend adapter for the external service and detector extension point."""

import time
from datetime import timedelta
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, FiniteFloat

from unified_format.unified_format import fmt_ts, parse_ts

from .system_service import knp_health


class Prediction(BaseModel):
    model_config = ConfigDict(strict=True)
    device_id: str
    timestamp: str
    target_timestamp: str
    pred_cpu_temp_c: FiniteFloat
    pred_gpu_temp_c: FiniteFloat | None = None
    model_name: Literal["knp_snn"]
    model_version: str | None = None


class ExternalModel:
    def __init__(self, client, selection, cooldown=10):
        self.client = client
        self.selection = selection
        self.cooldown = cooldown
        self.retry_at = 0
        self.connected = False
        self.needs_reset = True

    async def reset(self, device_id):
        self.needs_reset = True
        if self.selection != "persistence":
            response = await self.client.post("/reset", json={"device_id": device_id})
            response.raise_for_status()
            body = response.json()
            if (
                not isinstance(body, dict)
                or body.get("status") != "ok"
                or body.get("device_id") != device_id
            ):
                raise ValueError("Invalid KNP reset acknowledgement")
            self.needs_reset = False

    async def predict(self, record):
        target = fmt_ts(parse_ts(record.timestamp) + timedelta(minutes=1))
        output = {
            "timestamp": record.timestamp,
            "target_timestamp": target,
            "lower_bound_c": None,
            "upper_bound_c": None,
            "model_name": "persistence",
            "model_version": "1.0",
            "is_fallback": self.selection != "persistence",
        }
        for chip in ("cpu", "gpu"):
            field = chip + "_temp_c"
            output["pred_" + field] = (
                None if field in record.filled_fields else getattr(record, field)
            )
        if self.selection == "persistence" or time.monotonic() < self.retry_at:
            return output
        try:
            if not self.connected:
                online, _, _ = await knp_health(self.client)
                if not online:
                    raise ValueError("KNP is not ready")
            if self.needs_reset or record.history_reset:
                await self.reset(record.device_id)
            response = await self.client.post(
                "/predict",
                json={
                    "device_id": record.device_id,
                    "timestamp": record.timestamp,
                    "features": record.to_model_dict(),
                    "history_reset": record.history_reset,
                },
            )
            response.raise_for_status()
            prediction = Prediction.model_validate(response.json())
            if (
                prediction.device_id,
                prediction.timestamp,
                prediction.target_timestamp,
            ) != (record.device_id, record.timestamp, target):
                raise ValueError(
                    "KNP returned a prediction for another device or minute"
                )
            output.update(
                prediction.model_dump(exclude={"device_id"}), is_fallback=False
            )
            self.connected = True
        except (httpx.HTTPError, ValueError, AttributeError):
            self.connected = False
            self.needs_reset = True
            self.retry_at = time.monotonic() + self.cooldown
        return output
