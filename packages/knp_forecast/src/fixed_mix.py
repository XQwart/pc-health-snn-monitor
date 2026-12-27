"""Attenuate integer encoder synapses without changing other Global inputs."""

import numpy as np

DIRECT = 336 + 256


def project(original, alpha):
    """Snap to the original per-cell magnitudes or zero, ties toward zero."""
    if not np.issubdtype(original.dtype, np.signedinteger) or not 0 <= alpha <= 1:
        raise ValueError("expected signed integer weights and 0 <= alpha <= 1")
    out = original.copy()
    for j, col in enumerate(original.T):
        levels = np.unique(np.r_[0, np.abs(col.astype(np.int64))])
        if len(levels) > 5 or levels[-1] > 96:
            raise ValueError("invalid original codebook")
        direct = col[DIRECT:]
        distances = np.abs(alpha * np.abs(direct[:, None]) - levels)
        out[DIRECT:, j] = np.sign(direct) * levels[distances.argmin(1)]
    np.testing.assert_array_equal(out[:DIRECT], original[:DIRECT])
    return out
