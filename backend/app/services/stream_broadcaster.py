from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

from pydantic import BaseModel

from ..core.constants import WS_QUEUE_MAXSIZE
from ..schemas.stream_events import StreamEnvelope, StreamEventType

logger = logging.getLogger(__name__)


class StreamBroadcaster:
    """Non-blocking async pub/sub broadcaster for typed StreamEnvelope messages."""

    _maxsize: int
    _subscribers: set[asyncio.Queue[StreamEnvelope]]

    def __init__(self, maxsize: int = WS_QUEUE_MAXSIZE) -> None:
        if maxsize < 1:
            raise ValueError("Queue maxsize must be at least 1.")
        self._maxsize = maxsize
        self._subscribers = set()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self,
        *,
        maxsize: int | None = None,
    ) -> asyncio.Queue[StreamEnvelope]:
        queue_size = self._maxsize if maxsize is None else max(1, maxsize)
        queue: asyncio.Queue[StreamEnvelope] = asyncio.Queue(maxsize=queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[StreamEnvelope]) -> None:
        self._subscribers.discard(queue)

    @contextmanager
    def subscription(
        self,
        *,
        maxsize: int | None = None,
    ) -> Iterator[asyncio.Queue[StreamEnvelope]]:
        queue = self.subscribe(maxsize=maxsize)
        try:
            yield queue
        finally:
            self.unsubscribe(queue)

    def broadcast(
        self,
        event_type: StreamEventType | str,
        payload: BaseModel | dict[str, Any] | None = None,
        *,
        timestamp: str | None = None,
    ) -> StreamEnvelope:
        envelope = StreamEnvelope.create(
            event_type,
            payload,
            timestamp=timestamp,
        )
        self.publish_envelope(envelope)
        return envelope

    def publish_envelope(self, envelope: StreamEnvelope) -> int:
        """Deliver an envelope to all active subscribers without blocking."""
        delivered = 0
        for queue in tuple(self._subscribers):
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                logger.debug(
                    "Dropped oldest queued message for slow subscriber on %s event",
                    envelope.type.value,
                )
            with suppress(asyncio.QueueFull):
                queue.put_nowait(envelope)
                delivered += 1
        return delivered
