import asyncio

from realtime_features import DeviceBaseline, MinuteFeatureProcessor, ProcessorConfig

from ..exceptions.base_exceptions import AppError


async def prepare_processor(catalog, options, dev):
    processor = MinuteFeatureProcessor(
        ProcessorConfig(enable_online_baseline_fallback=True)
    )
    if options.calibration_file_id:
        calib = await asyncio.to_thread(catalog.validated, options.calibration_file_id)
        if calib.info["device_id"] != dev:
            raise AppError(422, "Калибровочная запись другого устройства")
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
    return processor
