from __future__ import annotations

import torch


def k_to_class(k: torch.Tensor, K: int) -> torch.Tensor:
    return (k + K).clamp(0, 2 * K)


def pearsonr_torch(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = x.flatten()
    y = y.flatten()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.std(unbiased=False) * y.std(unbiased=False) + eps
    return (x * y).mean() / denom


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, target_cls: torch.Tensor) -> torch.Tensor:
    pred = torch.argmax(logits, dim=-1)
    return (pred == target_cls).float().mean()


@torch.no_grad()
def z_accuracy(z_hat: torch.Tensor, z_true: torch.Tensor) -> torch.Tensor:
    return (z_hat == z_true).float().mean()


def compute_k_class_weights_from_tensor(k_tensor: torch.Tensor, K: int) -> torch.Tensor:
    ncls = 2 * K + 1
    k_cls = (k_tensor + K).clamp(0, 2 * K).reshape(-1)
    counts = torch.bincount(k_cls, minlength=ncls).float().clamp(min=1.0)
    w = counts.sum() / counts
    w = torch.clamp(w, 0.2, 5.0)
    w = w / w.mean()
    return w


def z_cap_from_lam(lam_tensor: torch.Tensor, z_max_cap: int) -> int:
    cap = int(torch.floor(1.0 / lam_tensor.min()).item())
    return min(cap, z_max_cap)


def pgfi_target_from_feat(feat: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    b = feat[..., 2]
    lam_t = lam.view(-1, 1, 1)
    b_norm = (b / (lam_t / 2.0)).clamp(0.0, 1.0)
    return (1.0 - b_norm).detach()


def wrapped_p_stats(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = p.mean(dim=-1)
    sd = p.std(dim=-1, unbiased=False).clamp(min=eps)
    return torch.cat([mu, sd], dim=1)


def ccc_gate_loss(g: torch.Tensor) -> torch.Tensor:
    g_med = g.median(dim=1, keepdim=True).values
    return (g - g_med).abs().mean()
