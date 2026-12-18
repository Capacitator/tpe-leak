import numpy as np
import pytest

from tpeleak.tpe import decrypt, encrypt, thumbnail

KEY = b"unit-test-key"


@pytest.mark.parametrize("block", [2, 4, 8, 16])
@pytest.mark.parametrize("channels", [None, 3])
def test_roundtrip_and_thumbnail(block, channels):
    rng = np.random.default_rng(block)
    shape = (64, 64) if channels is None else (64, 64, channels)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c = encrypt(img, KEY, "img-1", block, rounds=8)
    assert c.shape == img.shape and c.dtype == np.uint8
    assert np.array_equal(decrypt(c, KEY, "img-1", block, rounds=8), img)
    # block sums are preserved exactly -> identical thumbnail
    assert np.array_equal(thumbnail(c, block), thumbnail(img, block))


def test_extreme_values_survive():
    # all-0 and all-255 blocks have exactly one valid pair, the code must not divide by zero
    img = np.zeros((32, 32), np.uint8)
    img[:16] = 255
    c = encrypt(img, KEY, "x", 8)
    assert np.array_equal(c, img)
    assert np.array_equal(decrypt(c, KEY, "x", 8), img)


def test_wrong_key_or_id_does_not_decrypt():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    c = encrypt(img, KEY, "a", 8)
    assert not np.array_equal(decrypt(c, b"other", "a", 8), img)
    assert not np.array_equal(decrypt(c, KEY, "b", 8), img)


def test_ciphertext_actually_changes():
    rng = np.random.default_rng(1)
    img = rng.integers(20, 236, size=(64, 64), dtype=np.uint8)
    c = encrypt(img, KEY, "a", 8)
    assert np.mean(c != img) > 0.9
