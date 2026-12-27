"""Portable inference for joint_gain on CPU temperature, CPU load and RAM usage."""

import json
from pathlib import Path

import numpy as np


class Predictor:
    """One instance per device. Call reset() after a gap in minute samples."""

    def __init__(self, directory, device=None):
        directory = Path(directory)
        enc = json.loads((directory / "encoder.json").read_text())
        self.base = json.loads((directory / "baselines.json").read_text()).get(
            device, 0.0
        )
        # Only differences are used, so subtracting any constant baseline cancels out.
        self.thresholds = np.array([v["delta_thresholds"] for v in enc["metrics"]]) * (
            1 - enc["delta_tolerance"]
        )
        self.lookup = np.load(directory / "winner.npy", allow_pickle=False)
        self.reset()

    def reset(self):
        self.previous = np.full(3, np.nan)
        # One tick before the first input arrives at the KNP population.
        self.v = np.full(12, -1, dtype=np.int32)

    def update(self, cpu_temp_c, cpu_util_pct, mem_used_pct):
        """Pass None or NaN for missing measurements. Return next-minute class 0..4."""
        spikes = self.update_memory(cpu_temp_c, cpu_util_pct, mem_used_pct)
        return int(self.lookup[spikes @ (1 << np.arange(12))])

    def update_memory(self, cpu_temp_c, cpu_util_pct, mem_used_pct):
        """Advance the 12 Memory neurons for an external KNP readout."""
        current = np.array([cpu_temp_c, cpu_util_pct, mem_used_pct], dtype=float)
        current[~np.isfinite(current)] = np.nan
        current[0] -= self.base
        delta = current - self.previous
        self.previous = current
        count = (abs(delta[:, None]) >= self.thresholds).sum(1)
        direction = np.where(delta > 0, 1, -1)
        signed = count * direction
        strong = signed + direction * (count == self.thresholds.shape[1])
        self.v += (
            np.column_stack((signed, count, -signed, strong)).ravel().astype(np.int32)
        )
        self.v += np.where(self.v < 0, 1, -1)
        spikes = self.v >= 1
        self.v[spikes] = 0
        np.maximum(self.v, -32767, out=self.v)
        return spikes
