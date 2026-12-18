"""Two small models sized so the whole benchmark runs on a laptop CPU.

Both start with a 2x2 stride-2 "patchify" conv. Every TPE block size we
test is a multiple of 2, so this loses nothing an attacker could use (a
linear layer over a 2x2 patch can still compute the patch sum, i.e. the
thumbnail) and cuts the compute of everything after it by 4x.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


def _stem(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 2, stride=2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """Face-ID classifier, ~80k params, RGB 64x64 in."""

    def __init__(self, n_classes: int, w: int = 16):
        super().__init__()
        self.features = nn.Sequential(
            _stem(3, w),                              # 32x32
            _block(w, w), nn.MaxPool2d(2),            # 16x16
            _block(w, 2 * w), nn.MaxPool2d(2),        # 8x8
            _block(2 * w, 4 * w),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * w, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class TinyUNet(nn.Module):
    """Inversion network: ciphertext -> plaintext estimate.

    It predicts a residual on top of the upsampled thumbnail, which the
    attacker gets for free (block sums survive encryption). So the net only
    has to find whatever the thumbnail does *not* already say.
    """

    def __init__(self, w: int = 24):
        super().__init__()
        self.stem = _stem(6, w)                                      # 32
        self.e1, self.e2, self.e3 = _block(w, w), _block(w, 2 * w), _block(2 * w, 4 * w)
        self.d2, self.d1 = _block(6 * w, 2 * w), _block(3 * w, w)
        self.out = nn.Sequential(nn.Conv2d(w, 3 * 4, 1), nn.PixelShuffle(2))  # back to 64

    def forward(self, cipher, thumb_up):
        e1 = self.e1(self.stem(torch.cat([cipher, thumb_up], 1)))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(e3, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        return thumb_up + self.out(d1)
