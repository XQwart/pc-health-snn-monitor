import csv
import json
import logging
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from telemetry_importer.schema import validate_device_id

from unified_format import unified_format as uf

from ..core.constants import DATA_DIR, DEMO, ROOT
from ..exceptions.base_exceptions import AppError
from ..schemas.health_schemas import Device, RecordingItemOut
from ..schemas.recording_metadata import RecordingMetadata
from ..schemas.threshold_schemas import ThresholdPatch


@dataclass
class Recording:
    path: Path
    info: dict
    device: dict
    thresholds: dict
    fields: list[str]
    first_timestamp: str | None = None
    last_timestamp: str | None = None


def inspect(path, file_id, filename):
    meta_path = path.with_suffix(".meta.json")
    meta = None
    if meta_path.exists():
        meta = RecordingMetadata.model_validate_json(
            meta_path.read_text("utf-8-sig"), strict=True
        )
    validation_meta = meta.model_dump(exclude_unset=True) if meta else None
    thresholds = (meta.thresholds if meta else ThresholdPatch()).model_dump()
    fields = set()
    count = 0
    last = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if (
            header[: len(uf.FIELDS)] != uf.FIELDS
            or set(header[len(uf.FIELDS) :]) - uf.TARGETS.keys()
        ):
            raise ValueError("Ожидается заголовок Unified Format v1.0")
        while batch := list(islice(reader, 512)):
            if not count:
                first = batch[0]
                if (
                    validate_device_id(first["device_id"], first["source"])
                    != first["device_id"]
                ):
                    raise ValueError("device_id содержит пробельные символы")
                step = (
                    meta.step_s
                    if meta and "step_s" in meta.model_fields_set
                    else uf.detect_step(batch)
                )
                if validation_meta is not None:
                    validation_meta["step_s"] = step
                if step != 1:
                    raise ValueError(
                        "Поддерживаются только секундные записи (step_s=1)"
                    )
                if (
                    meta
                    and meta.device_id is not None
                    and meta.device_id != first["device_id"]
                ):
                    raise ValueError("meta.device_id отличается от CSV")
            if last and last >= batch[0]["timestamp"]:
                raise ValueError("Нарушен порядок UTC-меток")
            for row in batch:
                if (
                    None in row
                    or None in row.values()
                    or row["device_id"] != first["device_id"]
                ):
                    raise ValueError(
                        "Ожидается запись одного устройства с полными строками CSV"
                    )
                fields.update(k for k in uf.FEATURES if row[k])
            errors = uf.check_rows(batch, 1, validation_meta)
            if errors:
                raise ValueError(errors[0])
            count += len(batch)
            last = batch[-1]["timestamp"]
    if not count:
        raise ValueError("CSV не содержит строк данных")
    details = dict(meta.device) if meta else {}
    details.update(
        device_id=first["device_id"],
        device_type=details.get("type"),
        timezone=meta.conditions.source_timezone if meta else "UTC",
        admin_rights=meta.admin_rights if meta else None,
        gpu_backend=meta.recording.gpu_backend if meta else None,
    )
    has_gpu = any(k.startswith("gpu_") for k in fields)
    if not has_gpu:
        details["gpu_backend"] = "none"
    source_tool = (
        (meta.recorder.third_party_tool or meta.recorder.name) if meta else None
    )
    info = {
        "file_id": file_id,
        "filename": filename,
        "device_id": first["device_id"],
        "rows": count,
        "duration_s": int(
            (uf.parse_ts(last) - uf.parse_ts(first["timestamp"])).total_seconds()
        )
        + 1,
        "step_s": 1,
        "has_gpu": has_gpu,
        "has_meta": bool(meta),
        "source_tool": source_tool,
    }
    return Recording(
        path,
        RecordingItemOut.model_validate(info, strict=True).model_dump(),
        Device(**details).model_dump(),
        thresholds,
        [key for key in uf.FEATURES if key in fields],
        first["timestamp"],
        last,
    )


class RecordingRepository(dict):
    def __init__(self, uploads, recordings=None):
        super().__init__()
        self.uploads = uploads
        self.register(DEMO, "rec_pc2_demo_20261107", DEMO.name)
        for path in sorted((ROOT / "data/demo").glob("*.csv")):
            self.register(path, "rec_" + path.stem, path.name)
        for path in sorted((recordings or DATA_DIR / "recordings").glob("*.csv")):
            try:
                self.register(path, "file_" + path.stem, path.name)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                csv.Error,
                OverflowError,
            ) as exc:
                logging.getLogger("pc_health").warning(
                    "Skipping recording %s: %s", path, exc
                )
        for manifest in uploads.glob("upl_*/manifest.json"):
            try:
                name = json.loads(manifest.read_text("utf8"))["filename"]
                self.register(manifest.parent / "data.csv", manifest.parent.name, name)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                csv.Error,
                OverflowError,
            ) as exc:
                logging.getLogger("pc_health").warning(
                    "Skipping upload %s: %s", manifest.parent.name, exc
                )

    def register(self, path, key, name):
        self[key] = inspect(path, key, name)

    def validated(self, key):
        current = self.lookup(key)
        try:
            return inspect(current.path, key, current.info["filename"])
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            AttributeError,
            csv.Error,
            OverflowError,
        ) as exc:
            raise AppError(422, str(exc)) from exc

    def lookup(self, key):
        if key not in self:
            raise AppError(404, "Неизвестный file_id")
        return self[key]
