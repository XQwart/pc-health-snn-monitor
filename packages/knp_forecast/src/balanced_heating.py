"""Balanced binary replay of frozen Heating features in KNP Resource STDP."""

import numpy as np
from compare_dual_memory import read
from evaluate_expansion256 import hidden
from expansion256 import initialize_head
from multitick_head import load_data
from run_selective_low import BASE as ARCHIVE
from run_selective_low import MEM
from train_hybrid10 import train_teacher

EPOCHS = 5


def schedule(y, epochs=EPOCHS):
    """Cycle through shuffled pools without dropping any class permanently."""
    if y.ndim != 1 or not np.any(y == 0) or not np.any(y > 0) or np.any(y < 0):
        raise ValueError("need both binary classes")
    n = len(y)
    # Use the same draws across model seeds within a fold.
    rng = np.random.default_rng([n, 503])
    parts = []
    for group, size in ((y == 0, n - n // 2), (y > 0, n // 2)):
        pool = rng.permutation(np.flatnonzero(group))
        parts.append(np.resize(pool, (epochs, size)))
    return np.sort(np.column_stack(parts), axis=1)


def fit(out):
    old = ARCHIVE / out.parent.name / out.name
    src = MEM / out.parent.name / "ordinal"
    x, y = load_data(src, "fit")
    features = np.column_stack([x, hidden(old, "fit")])
    seed = int(out.name[-1])
    init = initialize_head(seed)
    with np.load(old / "heating/initial.npz") as z:
        np.testing.assert_array_equal(init[0], z["weights"])
        np.testing.assert_array_equal(init[1], z["head_mask"])
    original = read(old / "heating/training.json")
    if original["fit_windows"] != len(y) or len(original["epochs"]) != EPOCHS:
        raise ValueError("unmatched training budget")
    plan = schedule(y)
    out.mkdir(parents=True)
    np.savez_compressed(out / "sampling.npz", indices=plan)
    teacher = (y[:, None] >= 1) == (np.arange(20) >= 10)
    train_teacher(
        src,
        out / "heating",
        seed,
        EPOCHS,
        features,
        teacher,
        init=init,
        epoch_indices=plan,
    )
