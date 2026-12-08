from typing import Protocol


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
