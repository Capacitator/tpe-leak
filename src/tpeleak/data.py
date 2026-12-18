"""LFW faces, cropped to the face and shrunk to 64x64 RGB.

Source: the Hugging Face mirror logasja/lfw (parquet with image + label).
Download it once with scripts/get_data.sh. We keep people with at least
MIN_PER_PERSON photos and cap everyone at MAX_PER_PERSON, otherwise George
W. Bush alone is ~40% of the "people with >=20 photos" subset and accuracy
numbers stop meaning much.

64x64 is small on purpose: it divides by every block size we test
(2..32) and the whole benchmark runs on a laptop CPU.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
PARQUET = DATA / "lfw-train.parquet"
CACHE = DATA / "lfw64.npz"
MIN_PER_PERSON = 20
MAX_PER_PERSON = 40
SIZE = 64
CROP = (69, 181)  # 112x112 window around the face in the 250x250 LFW frame


def _build_cache(seed: int = 0) -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(PARQUET, columns=["image", "label"]).to_pydict()
    labels = np.array(table["label"])
    people, counts = np.unique(labels, return_counts=True)
    keep = people[counts >= MIN_PER_PERSON]
    rng = np.random.default_rng(seed)
    imgs, ys = [], []
    for new_id, person in enumerate(keep):
        idx = np.flatnonzero(labels == person)
        idx = np.sort(rng.permutation(idx)[:MAX_PER_PERSON])
        for i in idx:
            im = Image.open(io.BytesIO(table["image"][i]["bytes"])).convert("RGB")
            a, b = CROP
            im = im.crop((a, a, b, b)).resize((SIZE, SIZE), Image.BICUBIC)
            imgs.append(np.asarray(im, dtype=np.uint8))
            ys.append(new_id)
    np.savez_compressed(CACHE, x=np.stack(imgs), y=np.array(ys, np.int64))


def load_faces() -> tuple[np.ndarray, np.ndarray]:
    if not CACHE.exists():
        if not PARQUET.exists():
            raise FileNotFoundError(f"{PARQUET} missing, run scripts/get_data.sh first")
        _build_cache()
    d = np.load(CACHE)
    return d["x"], d["y"]


def split_per_person(labels: np.ndarray, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a fraction of *every* person's photos, so each test identity was seen in training."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for person in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == person))
        k = max(1, int(round(len(idx) * test_frac)))
        test.extend(idx[:k])
        train.extend(idx[k:])
    return np.array(sorted(train)), np.array(sorted(test))
