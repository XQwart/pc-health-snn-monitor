import asyncio
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from linux_sensors import VALUE_FIELDS, Probe, clean

from ...schemas.health_schemas import Device
from ...schemas.stream_events import now


class LiveLinuxSource:
    mode = "live"

    async def run(self, session, options, pending):
        # psutil's CPU reference is per thread. Keep discovery, priming and all reads together.
        if session.probe_factory is Probe and not sys.platform.startswith("linux"):
            raise RuntimeError("Живые датчики доступны только на Linux")
        async with session.probe_lock:
            if not session.stop_flag.is_set():
                await self.acquire(session, options, pending)

    async def acquire(self, session, options, pending):
        with ThreadPoolExecutor(max_workers=1) as pool:
            call = partial(asyncio.get_running_loop().run_in_executor, pool)
            probe = await call(
                partial(session.probe_factory, gpu_backend=options.gpu_backend)
            )
            try:
                if "cpu_temp_c" not in probe.available:
                    raise RuntimeError("Датчик температуры CPU недоступен")
                meta = await call(probe.device)
                session.device = Device(
                    **meta,
                    device_id=options.device_id,
                    device_type=meta.get("type"),
                    admin_rights=probe.admin_rights,
                    gpu_backend=probe.gpu_backend,
                ).model_dump()
                session.fields = list(probe.available)
                session.hardware_thresholds.update(probe.thresholds)
                session.thresholds.update(probe.thresholds)
                session.stream.publish("status", session.snapshot())
                await call(probe.settle_gpu, time, session.stop_flag.is_set)
                if session.stop_flag.is_set():
                    return
                await call(probe.prime)
                await session.delay(1)
                while await session.ready():
                    start = time.monotonic()
                    poll = call(probe.poll)
                    while not poll.done():
                        done, _ = await asyncio.wait({poll}, timeout=5)
                        if (
                            not done
                            and session.state == "running"
                            and not session.stop_flag.is_set()
                        ):
                            for minute in session.processor.advance_clock(
                                options.device_id, now()
                            ):
                                pending.put_nowait(minute)
                    values = poll.result()
                    if session.state == "running" and not session.stop_flag.is_set():
                        tick = {
                            "timestamp": now(),
                            "device_id": options.device_id,
                            "stage": "",
                            "source": "pc",
                        }
                        for k in VALUE_FIELDS:
                            tick[k] = (
                                clean(
                                    k,
                                    values.get(k),
                                    probe.thresholds.get("gpu_power_limit_w"),
                                )
                                if k in session.fields
                                else None
                            )
                        if (
                            not session.telemetry.ticks
                            or session.telemetry.ticks[-1]["timestamp"]
                            != tick["timestamp"]
                        ):
                            session.tick(tick, pending)
                    await session.delay(max(0, 1 - (time.monotonic() - start)))
            finally:
                await call(probe.close)
