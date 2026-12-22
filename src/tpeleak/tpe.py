"""Sum-preserving thumbnail-preserving encryption (TPE).

The scheme is the usual "pair substitution + in-block shuffle" construction
(Tajik et al. 2019, Zhang & Wang 2021 style):

  for each round:
      shuffle the pixels inside every block (keyed permutation)
      walk the shuffled block two pixels at a time; for a pair (p, q)
      with sum s, replace p by a keyed rotation inside the set of values
      that keep p + q == s, and set q = s - p

Because every step keeps the pair sum, every block keeps its sum, so the
block-mean thumbnail of the ciphertext is *exactly* the thumbnail of the
plaintext. Everything is a bijection, so decryption is exact.

Keys are derived per image: HMAC-SHA256(key, image_id || tag) seeds a
PCG64 generator. That's fine for a benchmark. It is NOT a vetted cipher,
don't put it in front of real photos.

Everything is vectorised over (blocks x channels) so a 512x512 RGB image
with 20 rounds takes well under a second on a laptop CPU.
"""
from __future__ import annotations

import hashlib
import hmac

import numpy as np


def _rng(key: bytes, image_id: str, tag: str) -> np.random.Generator:
    digest = hmac.new(key, f"{image_id}|{tag}".encode(), hashlib.sha256).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))


def _to_blocks(img: np.ndarray, b: int) -> tuple[np.ndarray, tuple]:
    """(H, W[, C]) -> (n_blocks * C, b*b) rows, plus what we need to undo it."""
    if img.ndim == 2:
        img = img[:, :, None]
    h, w, c = img.shape
    if h % b or w % b:
        raise ValueError(f"image {h}x{w} is not divisible by block size {b}")
    x = img.reshape(h // b, b, w // b, b, c).transpose(0, 2, 4, 1, 3)
    return x.reshape(-1, b * b), (h, w, c)


def _from_blocks(rows: np.ndarray, b: int, shape: tuple, squeeze: bool) -> np.ndarray:
    h, w, c = shape
    x = rows.reshape(h // b, w // b, c, b, b).transpose(0, 3, 1, 4, 2).reshape(h, w, c)
    return x[:, :, 0] if squeeze else x


def _round_material(rng: np.random.Generator, n: int, L: int):
    perm = np.argsort(rng.random((n, L)), axis=1)
    shift = rng.integers(0, 2**31, size=(n, L // 2), dtype=np.int64)
    return perm, shift


def _check_uint8(img: np.ndarray) -> None:
    # floats would be truncated and values outside 0..255 would wrap, silently
    if img.dtype != np.uint8:
        raise TypeError(f"expected a uint8 image, got {img.dtype}")


def encrypt(img: np.ndarray, key: bytes, image_id: str, block: int, rounds: int = 16) -> np.ndarray:
    _check_uint8(img)
    if block == 1:  # degenerate case: thumbnail == image, nothing to hide
        return img.copy()
    if (block * block) % 2:
        raise ValueError("block*block must be even")
    rows, shape = _to_blocks(img, block)
    x = rows.astype(np.int64)
    n, L = x.shape
    rng = _rng(key, image_id, f"tpe-b{block}")
    idx = np.arange(n)[:, None]
    for _ in range(rounds):
        perm, shift = _round_material(rng, n, L)
        x = x[idx, perm]
        p, q = x[:, 0::2], x[:, 1::2]
        s = p + q
        lo = np.maximum(0, s - 255)
        size = np.minimum(s, 255) - lo + 1
        p2 = lo + (p - lo + shift) % size
        x[:, 0::2], x[:, 1::2] = p2, s - p2
    return _from_blocks(x.astype(np.uint8), block, shape, img.ndim == 2)


def decrypt(cipher: np.ndarray, key: bytes, image_id: str, block: int, rounds: int = 16) -> np.ndarray:
    _check_uint8(cipher)
    if block == 1:
        return cipher.copy()
    rows, shape = _to_blocks(cipher, block)
    x = rows.astype(np.int64)
    n, L = x.shape
    rng = _rng(key, image_id, f"tpe-b{block}")
    material = [_round_material(rng, n, L) for _ in range(rounds)]
    idx = np.arange(n)[:, None]
    for perm, shift in reversed(material):
        p, q = x[:, 0::2], x[:, 1::2]
        s = p + q
        lo = np.maximum(0, s - 255)
        size = np.minimum(s, 255) - lo + 1
        p0 = lo + (p - lo - shift) % size
        x[:, 0::2], x[:, 1::2] = p0, s - p0
        inv = np.argsort(perm, axis=1)
        x = x[idx, inv]
    return _from_blocks(x.astype(np.uint8), block, shape, cipher.ndim == 2)


def thumbnail(img: np.ndarray, block: int) -> np.ndarray:
    """Block-mean thumbnail as float (exact means, no rounding)."""
    a = img.astype(np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    t = a.reshape(h // block, block, w // block, block, c).mean(axis=(1, 3))
    return t[:, :, 0] if img.ndim == 2 else t


def thumbnail_upsampled(img: np.ndarray, block: int) -> np.ndarray:
    """What an honest viewer of the thumbnail sees, blown back up to full size."""
    t = thumbnail(img, block)
    up = np.repeat(np.repeat(t, block, axis=0), block, axis=1)
    return np.clip(np.rint(up), 0, 255).astype(np.uint8)
