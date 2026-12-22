import hashlib

import numpy as np
import pytest

from tpeleak.tpe import decrypt, encrypt, thumbnail, thumbnail_upsampled

KEY = b"unit-test-key"


def _img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_known_answer():
    # if this breaks, the keystream changed (our code, or numpy's generator)
    # and old ciphertexts will not decrypt any more
    img = (np.arange(16 * 24 * 3) % 256).astype(np.uint8).reshape(16, 24, 3)
    c = encrypt(img, KEY, "kat", 8)
    assert hashlib.sha256(c.tobytes()).hexdigest() == (
        "932a35dc62d26584ff9ea4bb1f51c2fe64362cc6b0128270b8d204645b28f8e7"
    )


def test_same_key_and_id_same_ciphertext():
    img = _img(64, 64)
    assert np.array_equal(encrypt(img, KEY, "a", 8), encrypt(img, KEY, "a", 8))
    assert not np.array_equal(encrypt(img, KEY, "a", 8), encrypt(img, KEY, "b", 8))
    assert not np.array_equal(encrypt(img, KEY, "a", 8), encrypt(img, b"other", "a", 8))


@pytest.mark.parametrize("h,w,block", [(32, 96, 8), (96, 32, 16), (64, 64, 32), (64, 64, 64)])
def test_rectangular_and_big_blocks(h, w, block):
    img = _img(h, w)
    c = encrypt(img, KEY, "r", block)
    assert np.array_equal(thumbnail(c, block), thumbnail(img, block))
    assert np.array_equal(thumbnail_upsampled(c, block), thumbnail_upsampled(img, block))
    assert np.array_equal(decrypt(c, KEY, "r", block), img)


def test_input_is_not_modified():
    img = _img(32, 32)
    before = img.copy()
    c = encrypt(img, KEY, "a", 8)
    cipher_before = c.copy()
    decrypt(c, KEY, "a", 8)
    assert np.array_equal(img, before) and np.array_equal(c, cipher_before)


def test_block_one_is_identity():
    img = _img(8, 8)
    assert np.array_equal(encrypt(img, KEY, "a", 1), img)


@pytest.mark.parametrize("block", [3, 5])
def test_odd_block_rejected(block):
    with pytest.raises(ValueError):
        encrypt(_img(30, 30), KEY, "a", block)


def test_size_not_divisible_rejected():
    with pytest.raises(ValueError):
        encrypt(_img(60, 64), KEY, "a", 8)


@pytest.mark.parametrize("fn", [encrypt, decrypt])
def test_non_uint8_rejected(fn):
    with pytest.raises(TypeError):
        fn(np.zeros((16, 16), np.float32), KEY, "a", 8)
