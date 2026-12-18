"""Re-make results/samples_b*.npz (the picture grid) without re-running everything.

Same seed, split, key and training as experiments.py, only the inverter.
    python -m tpeleak.samples
"""
from __future__ import annotations

import numpy as np

from .data import load_faces, split_per_person
from .experiments import OUT, enc_all, sample_picks
from .tpe import thumbnail_upsampled
from .train import invert, train_inverter


def main(seed: int = 0, blocks=(4, 8, 16), epochs: int = 15):
    x, y = load_faces()
    tr, te = split_per_person(y, 0.25, seed)
    pick = sample_picks(y, te)
    for b in blocks:
        c = enc_all(x, f"master-key-{seed}".encode(), b)
        t = np.stack([thumbnail_upsampled(im, b) for im in x])
        rec = invert(train_inverter(c[tr], t[tr], x[tr], epochs, seed), c[te[pick]], t[te[pick]])
        np.savez_compressed(OUT / f"samples_b{b}.npz", plain=x[te[pick]], thumb=t[te[pick]],
                            cipher=c[te[pick]], recon=rec)
        print("block", b, "done", flush=True)


if __name__ == "__main__":
    main()
