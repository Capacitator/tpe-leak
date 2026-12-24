"""Print the README tables from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results"  # not from .experiments: that needs torch


def ms(vals):
    vals = np.asarray(vals)
    return f"{vals.mean():.3f} ± {vals.std():.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def main():
    res = json.loads((OUT / "results.json").read_text())
    ctl = json.loads((OUT / "controls.json").read_text())
    runs = res["runs"]
    blocks = sorted(runs[0]["blocks"], key=int)
    print(f"{res['n_images']} faces, {res['n_people']} people, chance {res['chance']:.3f}, "
          f"{len(runs)} seeds, plaintext acc {ms([r['plaintext_acc'] for r in runs])}\n")

    print("| block | thumbnail | ID acc, CNN on ciphertext | ID acc, CNN on thumbnail |")
    print("|---|---|---|---|")
    for b in blocks:
        side = 64 // int(b)
        print(f"| {b} | {side}x{side} | {ms([r['blocks'][b]['acc_cipher'] for r in runs])} "
              f"| {ms([r['blocks'][b]['acc_thumb'] for r in runs])} |")

    r0 = runs[0]["blocks"]
    print("\n| block | PSNR thumb | PSNR inverter (cipher+thumb) | PSNR control (thumb only) "
          "| re-ID thumb | re-ID inverter | re-ID control | re-ID thumb, all seeds: mean (range) |")
    print("|---|---|---|---|---|---|---|---|")
    for b in blocks:
        c = ctl["blocks"][b]
        raw = [r["blocks"][b]["reid_thumb"] for r in runs]
        print(f"| {b} | {r0[b]['psnr_thumb']:.2f} | {r0[b]['psnr_recon']:.2f} | {c['psnr_sr']:.2f} "
              f"| {r0[b]['reid_thumb']:.3f} | {r0[b]['reid_recon']:.3f} | {c['reid_sr']:.3f} "
              f"| {np.mean(raw):.3f} ({min(raw):.3f} to {max(raw):.3f}) |")

    abl = runs[0]["ablation"]
    print("\n| rounds | " + " | ".join(sorted(abl, key=int)) + " |")
    print("|---|" + "---|" * len(abl))
    print("| ID acc on ciphertext (block 8) | " + " | ".join(f"{abl[k]:.3f}" for k in sorted(abl, key=int)) + " |")
    print(f"\ntotal wall time: {res['seconds'] / 60:.0f} min")


if __name__ == "__main__":
    main()
