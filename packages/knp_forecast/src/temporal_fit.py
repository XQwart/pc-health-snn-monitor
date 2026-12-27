"""Complete missing native fits for the temporal comparison."""

import sys
from pathlib import Path

import numpy as np
from competitive256 import train
from encoder_skip import BASE, MEM, encoder, inputs
from forecast_data import load_split
from hidden256 import export
from homeostatic256 import train_hidden
from mix_encoder_skip import select
from scale_mix import MIX
from train_gain_mix import train as gain_train
from train_hybrid10 import train_teacher

GAIN = Path("runs/encoder_mix_train75")


def complete(raw_dir, fold, seed):
    if fold not in ("f40", "f50") or seed not in (1, 2):
        raise ValueError("only missing early folds")
    r = f"{fold}/seed{seed}"
    source = MEM / fold / "ordinal"
    base = BASE / r
    base.mkdir(exist_ok=True)
    if not (base / "hidden/epoch5.npz").exists():
        train_hidden(source, base, seed)
    if not (base / "features.json").exists():
        export(source, base)
    if not (base / "global/epoch5.npz").exists():
        train(source, base, seed, "global")
    out = MIX / r
    if not (out / "global/epoch5.npz").exists():
        x, y, _ = inputs(load_split(raw_dir, "train"), r, "fit", slice(None))
        lines, init, ids, pools = select(x[:, 592:], y, encoder(fold).labels(), seed)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "lines.npy", lines)
        np.savez_compressed(out / "selection.npz", ids=ids, pools=pools)
        train_teacher(
            source,
            out / "global",
            seed,
            5,
            np.column_stack([x[:, :592], x[:, 592 + lines]]),
            y[:, None] == np.arange(50) // 10,
            init=init,
        )
    if not (GAIN / r / "global/epoch5.npz").exists():
        gain_train(raw_dir, GAIN, r)


if __name__ == "__main__":
    complete(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
