from typing import Protocol


class TelemetrySource(Protocol):
    mode: str

    async def run(self, session, options, pending) -> None: ...
