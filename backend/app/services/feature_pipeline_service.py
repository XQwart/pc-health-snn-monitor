import asyncio
import csv
from datetime import datetime, timezone

from realtime_features import DeviceBaseline, MinuteFeatureProcessor, ProcessorConfig

from unified_format import unified_format as uf

from ..exceptions.base_exceptions import AppError

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python 3.10 compatibility
    UTC = timezone.utc  # noqa: UP017


def _recording_boundary_timestamps(recording) -> tuple[str, str]:
    if recording.first_timestamp and recording.last_timestamp:
        return recording.first_timestamp, recording.last_timestamp
    first_ts = last_ts = None
    with recording.path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if first_ts is None:
                first_ts = row["timestamp"]
            last_ts = row["timestamp"]
    if first_ts is None or last_ts is None:
        raise AppError(422, "CSV не содержит строк данных")
    return first_ts, last_ts


def _validate_calibration_chronology(calib, replay_recording) -> None:
    _, calib_last_ts = _recording_boundary_timestamps(calib)
    calib_last_min = uf.parse_ts(calib_last_ts).replace(second=0, microsecond=0)
    if replay_recording is not None:
        replay_first_ts, _ = _recording_boundary_timestamps(replay_recording)
        replay_first_min = uf.parse_ts(replay_first_ts).replace(
            second=0, microsecond=0
        )
        if calib_last_min >= replay_first_min:
            raise AppError(
                422,
                "Калибровочная запись должна предшествовать первой минуте воспроизведения",
            )
    else:
        now_min = datetime.now(UTC).replace(second=0, microsecond=0)
        if calib_last_min >= now_min:
            raise AppError(
                422,
                "Калибровочная запись должна предшествовать текущей минуте мониторинга",
            )


async def prepare_processor(catalog, options, dev, replay_recording=None):
    processor = MinuteFeatureProcessor(
        ProcessorConfig(enable_online_baseline_fallback=True)
    )
    calib = None
    if options.calibration_file_id:
        calib = await asyncio.to_thread(catalog.validated, options.calibration_file_id)
        if calib.info["device_id"] != dev:
            raise AppError(422, "Калибровочная запись другого устройства")
        await asyncio.to_thread(
            _validate_calibration_chronology, calib, replay_recording
        )
        try:
            await asyncio.to_thread(
                processor.fit_baseline_from_csv, calib.path, device_id=dev
            )
        except ValueError as exc:
            raise AppError(422, str(exc)) from exc
    base = processor.get_baseline(dev) or DeviceBaseline()
    if options.t_base_cpu_c is not None or options.t_base_gpu_c is not None:
        processor.set_baseline(
            dev,
            DeviceBaseline(
                options.t_base_cpu_c
                if options.t_base_cpu_c is not None
                else base.cpu_temp_base_c,
                options.t_base_gpu_c
                if options.t_base_gpu_c is not None
                else base.gpu_temp_base_c,
                dev,
            ),
        )
    return processor, calib
