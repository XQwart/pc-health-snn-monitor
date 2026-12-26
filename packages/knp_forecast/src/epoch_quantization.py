"""Project trained synapses onto the export codebook before another STDP epoch."""

import numpy as np
from export_native_altai import quantize_head_weights


def project(weights, mask):
    """Use AltAI magnitudes, then restore each neuron's native STDP scale."""
    if not np.isfinite(weights).all():
        raise ValueError("nonfinite weights")
    codes, stats = quantize_head_weights(weights, head_mask=mask)
    scales = np.array([c["scale_to_max"] for c in stats["columns"]])
    # The exporter's all-zero fallback must not create unit currents in KNP.
    codes[:, ~weights.any(axis=0)] = 0
    restored = (codes / scales).astype(np.float32)
    if np.any(np.abs(restored) > np.abs(weights).max(axis=0)):
        raise ValueError("projection exceeded the original weight range")
    return restored, codes, scales
