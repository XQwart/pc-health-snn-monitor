"""Causal inputs for the M100 CPU variant of the v2 host CNN."""

from dataclasses import dataclass

import numpy as np


def _channels(frames, mask, d_scale, level_scale):
    current = frames[:, :, 1:]
    out = np.empty((*current.shape[:2], 5, current.shape[-1]), dtype=np.float32)
    scale = d_scale[:, None]
    out[:, :, 0] = np.clip(np.diff(frames, axis=-1) / scale, -8, 8)
    out[:, :, 1] = np.clip((current - current[:, :, -1:]) / scale, -8, 8)
    out[:, :, 2] = np.clip((current - current.mean(axis=-1, keepdims=True)) / scale, -8, 8)
    out[:, :, 3] = mask
    out[:, :, 4] = np.clip(current / level_scale[:, None], -8, 8)
    return out


def cpu_windows(
    values: np.ndarray,
    indices: np.ndarray,
    d_scale: np.ndarray,
    fill: np.ndarray,
    level_scale: np.ndarray,
    window: int,
) -> np.ndarray:
    """Make [batch, metric, 5, window] input for one contiguous device segment."""
    values = np.asarray(values, dtype=np.float32)
    observed = np.isfinite(values)
    rows = np.arange(len(values))[:, None]
    last = np.maximum.accumulate(np.where(observed, rows, -1), axis=0)
    clean = np.where(last >= 0, np.take_along_axis(values, last, axis=0), fill)
    padded = np.pad(clean, ((window, 0), (0, 0)), mode="edge")
    padded_mask = np.pad(observed, ((window - 1, 0), (0, 0)), constant_values=False)
    # Include the minute preceding the window so its first delta is well-defined.
    frames = np.lib.stride_tricks.sliding_window_view(padded, window + 1, axis=0)[indices]
    mask = np.lib.stride_tricks.sliding_window_view(padded_mask, window, axis=0)[indices]
    return _channels(frames, mask, d_scale, level_scale)


@dataclass(frozen=True)
class CpuWindowHistory:
    frames: np.ndarray  # [W + 1, M], including the predecessor of the first window row
    mask: np.ndarray    # [W, M]; padding does not count as an observation

    @classmethod
    def advance(cls, previous, values, fill, window):
        """Return the next bounded history without mutating the previous step."""
        values = np.asarray(values, dtype=np.float32)
        observed = np.isfinite(values)
        clean = np.where(observed, values, fill if previous is None else previous.frames[-1])
        if previous is None:
            frames = np.repeat(clean[None, :], window + 1, axis=0)
            mask = np.zeros((window, len(values)), dtype=bool)
            mask[-1] = observed
        else:
            frames = np.concatenate((previous.frames[1:], clean[None, :]), axis=0)
            mask = np.concatenate((previous.mask[1:], observed[None, :]), axis=0)
        return cls(frames, mask)

    def as_input(self, d_scale: np.ndarray, level_scale: np.ndarray) -> np.ndarray:
        # Match the batch window's strides to keep float32 reductions identical.
        return _channels(self.frames.T[None], self.mask.T[None], d_scale, level_scale)
