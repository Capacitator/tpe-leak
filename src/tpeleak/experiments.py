"""Run the whole benchmark and dump numbers to results/results.json.

    python -m tpeleak.experiments            # full run, 3 seeds (~1h on an 8 GB M1, CPU only)
    python -m tpeleak.experiments --quick    # 1 seed, fewer epochs, smoke test

Threat model (deliberately generous to the attacker): the attacker knows
the algorithm, has a labelled set of *encrypted* photos of the people they
care about (e.g. a cloud provider that also sees who uploaded what), but
never sees a key. Every image is encrypted under its own ImageID, so no two
images share a keystream.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from .data import load_faces, split_per_person
from .tpe import encrypt, thumbnail_upsampled
from .train import accuracy, invert, train_classifier, train_inverter

OUT = Path(__file__).resolve().parents[2] / "results"
BLOCKS = [2, 4, 8, 16, 32]
ROUNDS = 16
ABLATION_BLOCK = 8
ABLATION_ROUNDS = [1, 2, 4, 8, 16]


def enc_all(x, key, block, rounds=ROUNDS):
    return np.stack([encrypt(im, key, f"lfw-{i}", block, rounds) for i, im in enumerate(x)])


def sample_picks(y, te, n=4):
    """Positions in te of one test photo each from n different people, spread over the gallery."""
    people = np.unique(y[te])
    chosen = people[np.linspace(0, len(people) - 1, n).astype(int)]
    return np.array([np.flatnonzero(y[te] == p)[0] for p in chosen])


def mean_metric(fn, a, b):
    return float(np.mean([fn(p, q) for p, q in zip(a, b)]))


def _ssim(a, b):
    return ssim(a, b, channel_axis=-1, data_range=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ep_cls, ep_inv = (8, 4) if args.quick else (30, 15)
    seeds = [0] if args.quick else list(range(args.seeds))

    x, y = load_faces()
    n_cls = int(y.max()) + 1
    print(f"{len(x)} faces, {n_cls} people, chance = {1 / n_cls:.3f}")
    res = {"n_images": len(x), "n_people": n_cls, "chance": 1 / n_cls, "rounds": ROUNDS,
           "epochs": {"classifier": ep_cls, "inverter": ep_inv}, "runs": []}
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    for seed in seeds:
        tr, te = split_per_person(y, 0.25, seed)
        key = f"master-key-{seed}".encode()
        plain_clf = train_classifier(x[tr], y[tr], n_cls, ep_cls, seed)
        run = {"seed": seed, "plaintext_acc": accuracy(plain_clf, x[te], y[te]), "blocks": {}, "ablation": {}}
        print(f"[seed {seed}] plaintext acc {run['plaintext_acc']:.3f}  ({time.time() - t0:.0f}s)")

        for b in BLOCKS:
            c = enc_all(x, key, b)
            t = np.stack([thumbnail_upsampled(im, b) for im in x])
            acc_c = accuracy(train_classifier(c[tr], y[tr], n_cls, ep_cls, seed), c[te], y[te])
            acc_t = accuracy(train_classifier(t[tr], y[tr], n_cls, ep_cls, seed), t[te], y[te])
            row = {
                "acc_cipher": acc_c,
                "acc_thumb": acc_t,
                "psnr_cipher": mean_metric(psnr, x[te], c[te]),
                "psnr_thumb": mean_metric(psnr, x[te], t[te]),
                "ssim_thumb": mean_metric(_ssim, x[te], t[te]),
                "reid_thumb": accuracy(plain_clf, t[te], y[te]),
            }
            if seed == seeds[0]:  # the inverter is the expensive part, one seed is enough to see the trend
                inv = train_inverter(c[tr], t[tr], x[tr], ep_inv, seed)
                rec = invert(inv, c[te], t[te])
                row |= {
                    "psnr_recon": mean_metric(psnr, x[te], rec),
                    "ssim_recon": mean_metric(_ssim, x[te], rec),
                    "reid_recon": accuracy(plain_clf, rec, y[te]),
                }
            run["blocks"][str(b)] = row
            print(f"[seed {seed}] b={b:2d} " + " ".join(f"{k}={v:.3f}" for k, v in row.items())
                  + f"  ({time.time() - t0:.0f}s)")
            if seed == seeds[0]:
                pick = sample_picks(y, te)
                np.savez_compressed(OUT / f"samples_b{b}.npz", plain=x[te[pick]], thumb=t[te[pick]],
                                    cipher=c[te[pick]], recon=rec[pick])

        for r in ABLATION_ROUNDS if seed == seeds[0] else []:
            c = enc_all(x, key, ABLATION_BLOCK, r)
            run["ablation"][str(r)] = accuracy(train_classifier(c[tr], y[tr], n_cls, ep_cls, seed), c[te], y[te])
            print(f"[seed {seed}] rounds={r:2d} acc_cipher={run['ablation'][str(r)]:.3f}")

        res["runs"].append(run)
        res["seconds"] = round(time.time() - t0)
        (OUT / ("results_quick.json" if args.quick else "results.json")).write_text(json.dumps(res, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
