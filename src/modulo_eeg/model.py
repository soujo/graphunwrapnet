from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .crf import crf_viterbi_decode
from .metrics import wrapped_p_stats, z_cap_from_lam


class GraphMix(nn.Module):
    def __init__(self, A_np: np.ndarray):
        super().__init__()
        A = torch.from_numpy(A_np.astype(np.float32))
        I = torch.eye(A.shape[0], dtype=torch.float32)
        A = A + I
        deg = A.sum(dim=1, keepdim=True).clamp(min=1.0)
        A = A / deg
        self.register_buffer("A", A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ij,bjth->bith", self.A, x)


class FiLMCalibrator(nn.Module):
    def __init__(self, C: int, H: int, hidden: int = 64):
        super().__init__()
        self.C = C
        self.H = H
        self.mlp = nn.Sequential(
            nn.Linear(2 * C, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * H),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, p_stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(p_stats)
        gamma, beta = out[:, : self.H], out[:, self.H :]
        return gamma, beta


class TemporalGraphTCN(nn.Module):
    def __init__(self, cfg: Config, in_feat: int = 5, hidden: int = 96, K: int = 4, layers: int = 6, dropout: float = 0.1, A_np: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg
        self.K = K
        self.k_ncls = 2 * K + 1
        self.hidden = hidden

        self.in_proj = nn.Linear(in_feat, hidden)
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.drop = nn.Dropout(dropout)
        self.gmix = GraphMix(A_np) if A_np is not None else None

        for i in range(layers):
            d = 2 ** i
            self.blocks.append(nn.Conv1d(hidden, hidden, kernel_size=3, padding=d, dilation=d))
            self.norms.append(nn.GroupNorm(8, hidden))

        self.k_out = nn.Linear(hidden, self.k_ncls)
        self.z_out = nn.Linear(hidden, cfg.z_max_cap + 1)
        self.pgfi_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.r_out = nn.Linear(hidden, 1)
        self.film = FiLMCalibrator(cfg.n_ch, hidden, hidden=cfg.film_hidden) if cfg.film_enabled else None

    def forward(self, feat: torch.Tensor, p_stats: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        B, C, T, _ = feat.shape
        h = self.in_proj(feat)

        film_reg = torch.zeros((), device=h.device, dtype=h.dtype)
        if self.cfg.film_enabled and self.film is not None and p_stats is not None:
            gamma, beta = self.film(p_stats)
            gamma = self.cfg.film_scale * gamma
            beta = self.cfg.film_scale * beta
            film_reg = gamma.pow(2).mean() + beta.pow(2).mean()
            gamma = gamma.view(B, 1, 1, self.hidden)
            beta = beta.view(B, 1, 1, self.hidden)
            h = (1.0 + gamma) * h + beta

        for conv, gn in zip(self.blocks, self.norms):
            x = h.reshape(B * C, T, -1).transpose(1, 2)
            x = conv(x)
            x = x.transpose(1, 2).reshape(B, C, T, -1)

            if self.gmix is not None:
                x = self.gmix(x)

            x = x.reshape(B * C, T, -1).transpose(1, 2)
            x = gn(x).transpose(1, 2).reshape(B, C, T, -1)
            x = F.gelu(x)
            x = self.drop(x)
            h = h + x

        k_logits = self.k_out(h)
        z_logits = self.z_out(h)
        g = torch.sigmoid(self.pgfi_head(h)).squeeze(-1)
        r_raw = self.r_out(h).squeeze(-1)
        return k_logits, z_logits, g, r_raw, film_reg


class HybridCRFModel(nn.Module):
    def __init__(self, cfg: Config, A_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        self.backbone = TemporalGraphTCN(
            cfg=cfg,
            in_feat=5,
            hidden=cfg.tcn_hidden,
            K=cfg.K_jump,
            layers=cfg.tcn_layers,
            dropout=cfg.dropout,
            A_np=A_np,
        )

    def forward(
        self,
        feat: torch.Tensor,
        p: torch.Tensor,
        lam: torch.Tensor,
        device: str,
        potts_beta: float = 0.0,
        decode: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        p_stats = wrapped_p_stats(p) if self.cfg.film_enabled else None

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            k_logits, z_logits, g, r_raw, film_reg = self.backbone(feat, p_stats=p_stats)

        k_logits = k_logits.float()
        z_logits = z_logits.float()
        g = g.float()
        r_raw = r_raw.float()
        film_reg = film_reg.float()

        z_cap = z_cap_from_lam(lam, self.cfg.z_max_cap)
        S = z_cap + 1

        B, C, T, _ = z_logits.shape
        N = B * C
        unary = z_logits[:, :, :, :S].reshape(N, T, S)
        klog = k_logits.reshape(N, T, 2 * self.cfg.K_jump + 1)
        gate = g.reshape(N, T)

        if self.cfg.use_residual:
            lam_t = lam.view(-1, 1, 1)
            r = (self.cfg.r_scale * lam_t) * torch.tanh(r_raw)
        else:
            r = torch.zeros_like(r_raw)

        z_hard = None
        if decode:
            z_best = crf_viterbi_decode(
                unary,
                klog,
                self.cfg.K_jump,
                S,
                pgfi_gate=gate,
                potts_beta=potts_beta,
                pgfi_temp_reduction=self.cfg.pgfi_temp_reduction,
            )
            z_hard = z_best.reshape(B, C, T)

        return k_logits, z_logits, g, r, film_reg, z_hard, z_cap
