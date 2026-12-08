import csv
import time
from pathlib import Path

from unified_format import unified_format as uf


def read_ticks(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            tick = {key: row[key] for key in uf.FIELDS[:4]}
            for key in uf.FEATURES:
                value = uf.num(row[key])
                tick[key] = (
                    int(value)
                    if value is not None and uf.SPEC[key][0] == "int"
                    else value
                )
            yield tick


class CsvReplaySource:
    mode = "replay"

    async def run(self, session, options, pending):
        rows = read_ticks(session.recording.path)
        generation = None
        deadline = 0.0
        try:
            for row in rows:
                if not await session.ready():
                    return
                if generation != session.clock_generation:
                    deadline = time.monotonic()
                    generation = session.clock_generation
                session.tick(row, pending)
                if session.row < session.recording.info["rows"]:
                    deadline += 1 / session.speed
                    await session.delay(max(0, deadline - time.monotonic()))
        finally:
            rows.close()
