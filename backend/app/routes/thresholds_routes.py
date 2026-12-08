from fastapi import APIRouter, HTTPException
from realtime_features import DeviceBaseline

from ..dependencies.services import SessionManagerDep
from ..schemas.threshold_schemas import ThresholdPatch, ThresholdsOut

router = APIRouter()


@router.get("/thresholds")
async def thresholds(s: SessionManagerDep) -> ThresholdsOut:
    return s.thresholds


@router.patch("/thresholds")
async def patch_thresholds(s: SessionManagerDep, body: ThresholdPatch) -> ThresholdsOut:
    values = {**s.thresholds, **body.model_dump(exclude_unset=True)}
    for chip in ("cpu", "gpu"):
        warn, crit = (values[chip + k] for k in ("_warn_c", "_crit_c"))
        if warn is not None and crit is not None and warn >= crit:
            raise HTTPException(
                400, "Порог предупреждения должен быть ниже критического"
            )
    if {"t_base_cpu_c", "t_base_gpu_c"} & body.model_fields_set:
        device_id = s.device["device_id"]
        s.processor.set_baseline(
            device_id,
            DeviceBaseline(
                device_id=device_id,
                cpu_temp_base_c=values["t_base_cpu_c"],
                gpu_temp_base_c=values["t_base_gpu_c"],
                method="manual",
            ),
        )
    if "t_base_cpu_c" in body.model_fields_set:
        s._manual_t_base_cpu = body.t_base_cpu_c is not None
    if "t_base_gpu_c" in body.model_fields_set:
        s._manual_t_base_gpu = body.t_base_gpu_c is not None
    if "deviation_cpu_c" in body.model_fields_set:
        s._manual_deviation_cpu = body.deviation_cpu_c is not None
    s.thresholds = values
    if not s._manual_deviation_cpu:
        s.sync_calibration_thresholds()
    s.stream.publish("status", s.snapshot())
    return s.thresholds
