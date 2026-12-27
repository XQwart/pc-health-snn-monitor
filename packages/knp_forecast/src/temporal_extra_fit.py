"""Fill missing HomeoSoft, balanced and dual-memory fits for temporal CV."""

import shutil
import sys
from pathlib import Path

from balanced_heating import ARCHIVE, MEM
from balanced_heating import fit as balanced_fit
from dual_memory import fit as dual_fit
from encoder_skip import BASE
from expansion256 import train_tree

DUAL = Path("runs/dual_memory_full")
BALANCED = Path("runs/balanced_heating_full")


def complete(r):
    if r not in {f"f{fold}/seed{seed}" for fold in (40, 50) for seed in (1, 2)}:
        raise ValueError("unexpected run")
    out = ARCHIVE / r
    out.mkdir(exist_ok=True)
    for split in ("fit", "cal", "val"):
        name = f"{split}_hidden.npz"
        shutil.copyfile(BASE / r / name, out / name)
    if not (out / "high/training.json").exists():
        train_tree(MEM / out.parent.name / "ordinal", out, int(r[-1]))
    if not (BALANCED / r / "heating/training.json").exists():
        balanced_fit(BALANCED / r)
    if not (DUAL / r / "high/training.json").exists():
        dual_fit(DUAL / r)


if __name__ == "__main__":
    complete(sys.argv[1])
