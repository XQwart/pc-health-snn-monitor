"""Built-in adapter registrations."""
from __future__ import annotations

from telemetry_importer.adapters.aida64 import AIDA64Adapter
from telemetry_importer.adapters.base import BaseAdapter, ParseStats, RawTable
from telemetry_importer.adapters.glances import GlancesAdapter
from telemetry_importer.adapters.hwinfo import HWiNFOAdapter
from telemetry_importer.adapters.nvidia_smi import NvidiaSmiAdapter
from telemetry_importer.registry import default_registry

for _cls in (HWiNFOAdapter, AIDA64Adapter, GlancesAdapter, NvidiaSmiAdapter):
    if _cls.metadata.name not in default_registry.names():
        default_registry.register(_cls)

__all__ = [
    "AIDA64Adapter",
    "BaseAdapter",
    "GlancesAdapter",
    "HWiNFOAdapter",
    "NvidiaSmiAdapter",
    "ParseStats",
    "RawTable",
]
