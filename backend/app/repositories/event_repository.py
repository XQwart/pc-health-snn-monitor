from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock
from typing import Any

from ..core.constants import (
    DEFAULT_EVENTS_LIMIT,
    EVENT_ID_PREFIX,
    MAX_EVENTS_LIMIT,
)
from ..core.ids import new_id
from ..core.numeric import sanitize_finite
from ..schemas.event_schemas import (
    AlertEventOut,
    EventSeverityEnum,
    EventStatusEnum,
)


@dataclass(frozen=True, slots=True)
class EventRecordInput:
    device_id: str
    code: str
    severity: EventSeverityEnum | str
    title: str
    message: str
    timestamp: str
    metrics_snapshot: Mapping[str, Any] | None = None


def _clean_snapshot(metrics_snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    if not metrics_snapshot:
        return {}
    return dict(sanitize_finite(metrics_snapshot))


class EventRepository:
    """In-memory alert and system event store with active incident deduplication."""

    _events: dict[str, AlertEventOut]
    _active_index: dict[tuple[str, str], str]
    _sequence: dict[str, int]
    _seq_counter: int
    _lock: Lock

    def __init__(self) -> None:
        self._events = {}
        self._active_index = {}
        self._sequence = {}
        self._seq_counter = 0
        self._lock = Lock()

    def _next_sequence(self) -> int:
        self._seq_counter += 1
        return self._seq_counter

    def _sorted_events_unlocked(self) -> list[AlertEventOut]:
        return sorted(
            self._events.values(),
            key=lambda event: (event.started_at, self._sequence.get(event.id, 0)),
            reverse=True,
        )

    def upsert_active(self, spec: EventRecordInput) -> tuple[AlertEventOut, bool]:
        """Open or update an active incident for (device_id, code)."""
        resolved_severity = EventSeverityEnum(spec.severity)
        snapshot = _clean_snapshot(spec.metrics_snapshot)
        key = (spec.device_id, spec.code)

        with self._lock:
            existing_id = self._active_index.get(key)
            if existing_id is None:
                event = AlertEventOut(
                    id=new_id(EVENT_ID_PREFIX),
                    device_id=spec.device_id,
                    severity=resolved_severity,
                    status=EventStatusEnum.ACTIVE,
                    code=spec.code,
                    title=spec.title,
                    message=spec.message,
                    started_at=spec.timestamp,
                    updated_at=spec.timestamp,
                    ended_at=None,
                    metrics_snapshot=snapshot,
                )
                self._events[event.id] = event
                self._active_index[key] = event.id
                self._sequence[event.id] = self._next_sequence()
                return event, True

            existing = self._events[existing_id]
            changed = (
                existing.severity is not resolved_severity
                or existing.title != spec.title
                or existing.message != spec.message
                or existing.updated_at != spec.timestamp
                or existing.metrics_snapshot != snapshot
            )
            if not changed:
                return existing, False

            updated = existing.model_copy(
                update={
                    "severity": resolved_severity,
                    "title": spec.title,
                    "message": spec.message,
                    "updated_at": spec.timestamp,
                    "metrics_snapshot": snapshot,
                }
            )
            self._events[existing_id] = updated
            return updated, True

    def resolve_active(
        self,
        device_id: str,
        code: str,
        timestamp: str,
        metrics_snapshot: Mapping[str, Any] | None = None,
    ) -> AlertEventOut | None:
        """Mark an active incident as resolved and remove it from the active index."""
        key = (device_id, code)
        with self._lock:
            event_id = self._active_index.pop(key, None)
            if event_id is None:
                return None
            existing = self._events.get(event_id)
            if existing is None:
                return None

            updates: dict[str, Any] = {
                "status": EventStatusEnum.RESOLVED,
                "updated_at": timestamp,
                "ended_at": timestamp,
            }
            if metrics_snapshot is not None:
                updates["metrics_snapshot"] = _clean_snapshot(metrics_snapshot)

            resolved = existing.model_copy(update=updates)
            self._events[event_id] = resolved
            return resolved

    def record_oneshot(self, spec: EventRecordInput) -> AlertEventOut:
        """Record an instantaneous informational or lifecycle event."""
        event = AlertEventOut(
            id=new_id(EVENT_ID_PREFIX),
            device_id=spec.device_id,
            severity=EventSeverityEnum(spec.severity),
            status=EventStatusEnum.RESOLVED,
            code=spec.code,
            title=spec.title,
            message=spec.message,
            started_at=spec.timestamp,
            updated_at=spec.timestamp,
            ended_at=spec.timestamp,
            metrics_snapshot=_clean_snapshot(spec.metrics_snapshot),
        )
        with self._lock:
            self._events[event.id] = event
            self._sequence[event.id] = self._next_sequence()
        return event

    def active_codes(self, device_id: str) -> set[str]:
        with self._lock:
            return {
                code for dev_id, code in self._active_index if dev_id == device_id
            }

    def active_count(
        self, severity: EventSeverityEnum | str | None = None
    ) -> int:
        resolved = EventSeverityEnum(severity) if severity is not None else None
        with self._lock:
            if resolved is None:
                return len(self._active_index)
            return sum(
                1
                for event_id in self._active_index.values()
                if self._events[event_id].severity is resolved
            )

    def list_events(
        self,
        severity: EventSeverityEnum | str | None = None,
        active_only: bool = False,
        limit: int = DEFAULT_EVENTS_LIMIT,
        offset: int = 0,
    ) -> tuple[list[AlertEventOut], int]:
        """Return a newest-first page of filtered events together with total count."""
        resolved_severity = (
            EventSeverityEnum(severity) if severity is not None else None
        )
        clamped_limit = max(1, min(limit, MAX_EVENTS_LIMIT))
        clamped_offset = max(0, offset)

        with self._lock:
            filtered = [
                event
                for event in self._sorted_events_unlocked()
                if (resolved_severity is None or event.severity is resolved_severity)
                and (not active_only or event.status is EventStatusEnum.ACTIVE)
            ]

        total = len(filtered)
        return filtered[clamped_offset : clamped_offset + clamped_limit], total

    def all_events(self) -> list[AlertEventOut]:
        with self._lock:
            return self._sorted_events_unlocked()

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._active_index.clear()
            self._sequence.clear()
            self._seq_counter = 0
