"""results/results.json -> the three figures in the README."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def agg(runs, key, blocks):
    v = np.array([[r["blocks"][b][key] for b in blocks] for r in runs if key in r["blocks"][blocks[0]]])
    return v.mean(0), v.std(0)


def main(name="results.json"):
    res = json.loads((OUT / name).read_text())
    runs = res["runs"]
    blocks = sorted(runs[0]["blocks"], key=int)
    bx = [int(b) for b in blocks]
    plain = np.mean([r["plaintext_acc"] for r in runs])

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for key, label, style in [("acc_cipher", "CNN trained on TPE ciphertext", "o-"),
                              ("acc_thumb", "CNN trained on the thumbnail only", "s--"),
                              ("reid_recon", "plaintext CNN on inverted ciphertext", "^:")]:
        m, s = agg(runs, key, blocks)
        ax.errorbar(bx, m, yerr=s, fmt=style, capsize=3, label=label)
    ax.axhline(plain, color="k", lw=0.8, label=f"no encryption ({plain:.2f})")
    ax.axhline(res["chance"], color="grey", lw=0.8, ls="--", label=f"chance ({res['chance']:.3f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bx, [str(b) for b in bx])
    ax.set_xlabel("TPE block size (px, on a 64x64 face)")
    ax.set_ylabel("face identification accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "privacy_curve.png", dpi=180)

    abl = runs[0]["ablation"]
    rs = sorted(abl, key=int)
    v = np.array([[r["ablation"][k] for k in rs] for r in runs if r["ablation"]])
    thumb8 = np.mean([r["blocks"]["8"]["acc_thumb"] for r in runs])
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.bar(range(len(rs)), v.mean(0), yerr=v.std(0), capsize=3, color="#4c72b0")
    ax.axhline(thumb8, color="#c44e52", ls="--", lw=1, label=f"thumbnail-only ({thumb8:.2f})")
    ax.set_xticks(range(len(rs)), rs)
    ax.set_xlabel("encryption rounds (block 8)")
    ax.set_ylabel("ID accuracy on ciphertext")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rounds_ablation.png", dpi=180)

    shown = [b for b in ("4", "8", "16") if (OUT / f"samples_b{b}.npz").exists()]
    cols = ["plain", "thumb", "cipher", "recon"]
    titles = ["original", "thumbnail", "TPE ciphertext", "attack output"]
    n = 4
    fig, axes = plt.subplots(len(shown) * n, 4, figsize=(4.4, 1.15 * len(shown) * n))
    for i, b in enumerate(shown):
        d = np.load(OUT / f"samples_b{b}.npz")
        for j in range(n):
            for k, col in enumerate(cols):
                a = axes[i * n + j, k]
                a.imshow(d[col][j])
                a.set_xticks([]), a.set_yticks([])
                if i * n + j == 0:
                    a.set_title(titles[k], fontsize=8)
                if k == 0 and j == 0:
                    a.set_ylabel(f"block {b}", fontsize=8)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "samples.png", dpi=150)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main(*sys.argv[1:])
