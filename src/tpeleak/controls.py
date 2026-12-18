"""The control that keeps the inversion result honest.

The inverter in experiments.py gets the ciphertext *and* the thumbnail.
If it beats the plain thumbnail, that could be ciphertext leakage, or it
could just be a face prior (it learned to super-resolve faces). To tell
them apart, train the exact same network with the ciphertext input
blanked out. Whatever the full inverter gains over this one is what the
ciphertext itself gave away.

    python -m tpeleak.controls
"""
from __future__ import annotations

import json
import time

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from .data import load_faces, split_per_person
from .experiments import BLOCKS, OUT
from .tpe import thumbnail_upsampled
from .train import accuracy, invert, train_classifier, train_inverter


def main(seed: int = 0, ep_cls: int = 30, ep_inv: int = 15):
    x, y = load_faces()
    n_cls = int(y.max()) + 1
    tr, te = split_per_person(y, 0.25, seed)
    plain_clf = train_classifier(x[tr], y[tr], n_cls, ep_cls, seed)  # same seed -> same model as the main run
    out, t0 = {"seed": seed, "blocks": {}}, time.time()
    for b in BLOCKS:
        t = np.stack([thumbnail_upsampled(im, b) for im in x])
        blank = np.zeros_like(t)
        inv = train_inverter(blank[tr], t[tr], x[tr], ep_inv, seed)
        rec = invert(inv, blank[te], t[te])
        row = {
            "psnr_sr": float(np.mean([psnr(a, r) for a, r in zip(x[te], rec)])),
            "ssim_sr": float(np.mean([ssim(a, r, channel_axis=-1, data_range=255) for a, r in zip(x[te], rec)])),
            "reid_sr": accuracy(plain_clf, rec, y[te]),
        }
        out["blocks"][str(b)] = row
        print(f"b={b:2d} " + " ".join(f"{k}={v:.3f}" for k, v in row.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        (OUT / "controls.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
