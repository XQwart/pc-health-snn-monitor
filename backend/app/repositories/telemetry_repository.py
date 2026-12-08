import json
import os
import tempfile
from collections import deque
from threading import Lock


class MinuteSnapshot:
    """A fixed prefix of the archive, readable even after a session reset."""

    def __init__(self, archive, size, lock):
        self._reader = os.fdopen(os.dup(archive.fileno()), "rb", buffering=0)
        self.size = size
        self.lock = lock

    def close(self):
        self._reader.close()

    def chunks(self):
        offset = 0
        while offset < self.size:
            # Duplicated descriptors share a cursor with the writer on Unix and Windows.
            with self.lock:
                self._reader.seek(offset)
                chunk = self._reader.read(min(65536, self.size - offset))
            if not chunk:
                raise OSError("Incomplete minute archive")
            offset += len(chunk)
            yield chunk


class TelemetryRepository:
    def __init__(self):
        self.ticks = deque(maxlen=3600)
        self.minutes = deque(maxlen=1440)
        self.forecast = None
        self.minutes_total = 0
        self.maxima = dict.fromkeys(("cpu_temp_c", "cpu_temp_max_c", "gpu_temp_c"))
        self._archive = None
        self._size = 0
        self._lock = Lock()

    def add_minute(self, point):
        encoded = json.dumps(
            point, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        with self._lock:
            if self._archive is None:
                # The session owns the file across requests and closes it on reset or shutdown.
                self._archive = tempfile.TemporaryFile(buffering=0)  # noqa: SIM115
            self._archive.seek(self._size)
            fragment = (b"," if self.minutes_total else b"") + encoded
            if self._archive.write(fragment) != len(fragment):
                raise OSError("Incomplete minute archive write")
            self._size += len(fragment)
        self.minutes.append(point)
        self.minutes_total += 1
        for field, previous in self.maxima.items():
            value = point.get(field)
            if value is not None and (previous is None or value > previous):
                self.maxima[field] = value

    def archive_snapshot(self):
        if self._archive is not None:
            return MinuteSnapshot(self._archive, self._size, self._lock)
        return None

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None
