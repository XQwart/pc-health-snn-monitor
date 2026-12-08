from typing import Protocol

from .overheat_detector import OverheatingDetector, default_detector_factory


class Detector(Protocol):
    def evaluate(
        self, minute: dict, previous: dict | None, forecast: dict, thresholds: dict
    ) -> tuple[dict, list[dict]]: ...


def unknown(timestamp):
    return {
        "status": "unknown",
        "reasons": [],
        "title": "Оценка недоступна",
        "description": "Детектор перегрева не подключён.",
        "updated_at": timestamp,
    }


__all__ = ["Detector", "OverheatingDetector", "default_detector_factory", "unknown"]
