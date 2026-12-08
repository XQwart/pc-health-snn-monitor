import asyncio
import csv
import json
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from fastapi import HTTPException
from telemetry_importer.models import PipelineConfig
from telemetry_importer.parsing import resolve_timezone
from telemetry_importer.pipeline import TelemetryPipeline

from ..repositories.recording_repository import inspect
from ..schemas.session_schemas import Replay


def convert(directory, filename, key, source, device_id, timezone, allow_partial):
    raw = directory / "input"
    path = directory / "data.csv"
    adapter, tool, issues = "unified", "Unified Format v1.0", []
    with raw.open("rb") as stream:
        unified = (
            stream.read(1024)
            .removeprefix(b"\xef\xbb\xbf")
            .startswith(b"timestamp,device_id,source,stage,")
        )
    if source == "unified" or unified:
        if (directory / "gpu").exists():
            raise ValueError("enrich_gpu_file применим только к исходному логу")
        raw.rename(path)
    else:
        if path.with_suffix(".meta.json").exists():
            raise ValueError("meta_file применим к Unified CSV")
        gpu = directory / "gpu"
        config = PipelineConfig(
            source=source,
            device_id=device_id,
            timezone=timezone,
            allow_partial=allow_partial,
            out_dir=directory,
            enrich_gpu_path=gpu if gpu.exists() else None,
            write_report_json=False,
        )
        result = TelemetryPipeline().run(raw, config)
        result.csv_path.rename(path)
        result.meta_path.rename(path.with_suffix(".meta.json"))
        adapter, tool, issues = (
            result.report.adapter_name,
            result.report.tool_name,
            result.report.issues,
        )
        raw.unlink()
        gpu.unlink(missing_ok=True)
    recording = inspect(path, key, filename)
    return recording, {
        "file_id": key,
        "filename": filename,
        "adapter_name": adapter,
        "tool_name": tool,
        "device_id": recording.device["device_id"],
        "step_s": 1,
        "rows_written": recording.info["rows"],
        "fields_available": recording.fields,
        "has_gpu": recording.info["has_gpu"],
        "issues": issues,
        "session": None,
    }


async def import_upload(
    s,
    directory,
    limit_bytes,
    file,
    meta_file,
    enrich_gpu_file,
    source,
    device_id,
    timezone,
    allow_partial,
    auto_start,
    speed,
):
    if auto_start:
        s.available()
    try:
        resolve_timezone(timezone)
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, "Неизвестный часовой пояс") from exc
    key = "upl_" + uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=directory))
    destination = directory / key
    filename = Path((file.filename or "upload.csv").replace("\\", "/")).name
    try:
        size = 0
        for part, name in (
            (file, "input"),
            (meta_file, "data.meta.json"),
            (enrich_gpu_file, "gpu"),
        ):
            if part is None:
                continue
            if part.size == 0:
                raise HTTPException(400, "Пустой файл")
            with (folder / name).open("wb") as target:
                while chunk := await part.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit_bytes:
                        raise HTTPException(413, "Превышен лимит загрузки")
                    target.write(chunk)
        conversion = asyncio.create_task(
            asyncio.to_thread(
                convert,
                folder,
                filename,
                key,
                source,
                device_id,
                timezone,
                allow_partial,
            )
        )
        try:
            recording, response = await asyncio.shield(conversion)
        except asyncio.CancelledError:
            # The worker may still be writing into the staging directory.
            with suppress(Exception):
                await conversion
            raise
        (folder / "manifest.json").write_text(
            json.dumps({"filename": filename}), "utf8"
        )

        def publish():
            folder.rename(destination)
            recording.path = destination / "data.csv"
            s.catalog[key] = recording

        if auto_start:
            try:
                response["session"] = await s.start_recording(
                    Replay(file_id=key, speed=speed), recording, publish
                )
            except BaseException:
                if key in s.catalog:
                    del s.catalog[key]
                    shutil.rmtree(destination)
                raise
        else:
            publish()
        return response
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        csv.Error,
    ) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if folder.exists():
            shutil.rmtree(folder)
