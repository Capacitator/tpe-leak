from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import SmallCNN, TinyUNet

DEVICE = "cpu"  # these models are too small for MPS to win; CPU is faster and deterministic


def _t(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()


def train_classifier(x_tr, y_tr, n_classes, epochs=60, seed=0) -> SmallCNN:
    torch.manual_seed(seed)
    model = SmallCNN(n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(x_tr) + 31) // 32))
    X, Y = _t(x_tr), torch.from_numpy(y_tr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(32):
            xb = X[idx]
            flip = torch.rand(len(xb), generator=g) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
            loss = F.cross_entropy(model(xb), Y[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def accuracy(model, x, y) -> float:
    pred = model(_t(x)).argmax(1).numpy()
    return float((pred == y).mean())


def train_inverter(c_tr, t_tr, p_tr, epochs=120, seed=0) -> TinyUNet:
    torch.manual_seed(seed)
    model = TinyUNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * ((len(c_tr) + 15) // 16))
    C, T, P = _t(c_tr), _t(t_tr), _t(p_tr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(C), generator=g).split(16):
            loss = F.l1_loss(model(C[idx], T[idx]), P[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def invert(model, c, t) -> np.ndarray:
    out = model(_t(c), _t(t)).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    return np.rint(out * 255).astype(np.uint8)
