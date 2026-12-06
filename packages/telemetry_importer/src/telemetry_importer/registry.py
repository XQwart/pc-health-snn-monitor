"""Plugin-style adapter registry supporting explicit selection and auto-detection."""
from __future__ import annotations

from typing import Type

from telemetry_importer.adapters.base import BaseAdapter, RawTable
from telemetry_importer.models import AdapterMetadata


class AdapterRegistry:
    """Central registry for telemetry log adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, Type[BaseAdapter]] = {}

    def register(self, adapter_cls: Type[BaseAdapter]) -> Type[BaseAdapter]:
        name = adapter_cls.metadata.name.strip().lower()
        if not name:
            raise ValueError("Имя адаптера не может быть пустым")
        if name in self._adapters:
            raise ValueError(f"Адаптер '{name}' уже зарегистрирован")
        self._adapters[name] = adapter_cls
        return adapter_cls

    def get(self, name: str) -> BaseAdapter:
        key = name.strip().lower()
        if key not in self._adapters:
            available = ", ".join(sorted(self._adapters))
            raise KeyError(f"Неизвестный источник '{name}'. Доступные адаптеры: {available}")
        return self._adapters[key]()

    def list_metadata(self) -> list[AdapterMetadata]:
        return [cls.metadata for _, cls in sorted(self._adapters.items())]

    def names(self) -> list[str]:
        return sorted(self._adapters)

    def auto_detect(self, table: RawTable, *, min_confidence: float = 0.5) -> tuple[BaseAdapter, float]:
        """Score every registered adapter and return the highest-confidence match."""
        scored: list[tuple[float, BaseAdapter]] = []
        for cls in self._adapters.values():
            adapter = cls()
            score = adapter.probe(table)
            scored.append((score, adapter))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored or scored[0][0] < min_confidence:
            scores_str = ", ".join(f"{a.metadata.name}={s:.2f}" for s, a in scored)
            raise ValueError(
                f"Не удалось автоматически определить формат файла (оценки: {scores_str}). "
                f"Укажите источник явно через --source ({', '.join(self.names())})."
            )
        if len(scored) > 1 and (scored[0][0] - scored[1][0]) < 0.05 and scored[1][0] >= min_confidence:
            raise ValueError(
                f"Неоднозначное определение формата: {scored[0][1].metadata.name} ({scored[0][0]:.2f}) "
                f"и {scored[1][1].metadata.name} ({scored[1][0]:.2f}). Укажите --source явно."
            )
        return scored[0][1], scored[0][0]


default_registry = AdapterRegistry()


def register_adapter(adapter_cls: Type[BaseAdapter]) -> Type[BaseAdapter]:
    """Decorator registering an adapter in the default global registry."""
    return default_registry.register(adapter_cls)
