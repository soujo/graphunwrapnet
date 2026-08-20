from __future__ import annotations

import torch


_CRF_CACHE: dict[tuple[int, int, str, str], tuple[torch.Tensor, ...]] = {}


def get_crf_cache(K: int, S: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    key = (K, S, device.type, str(dtype))
    if key in _CRF_CACHE:
        return _CRF_CACHE[key]
    prev = torch.arange(S, device=device).view(S, 1)
    curr = torch.arange(S, device=device).view(1, S)
    delta = curr - prev
    cls = (delta + K).clamp(0, 2 * K).long()
    valid = (delta >= -K) & (delta <= K)
    nonzero = delta != 0
    neg_inf = torch.tensor(-1e9, device=device, dtype=dtype)
    _CRF_CACHE[key] = (cls, valid, nonzero, neg_inf)
    return _CRF_CACHE[key]


def build_trans(
    k_logits_t: torch.Tensor,
    cls: torch.Tensor,
    valid: torch.Tensor,
    nonzero: torch.Tensor,
    neg_inf: torch.Tensor,
    potts_beta: float,
) -> torch.Tensor:
    gathered = k_logits_t[:, cls]
    trans = neg_inf + torch.zeros_like(gathered)
    trans[:, valid] = gathered[:, valid]
    if potts_beta > 0:
        trans = trans - potts_beta * nonzero.unsqueeze(0).to(trans.dtype)
    return trans


def _apply_pgfi_temperature(
    k_logits_t: torch.Tensor,
    pgfi_gate_t: torch.Tensor | None,
    pgfi_temp_reduction: float,
) -> torch.Tensor:
    if pgfi_gate_t is None:
        return k_logits_t
    temp = (1.0 - pgfi_temp_reduction * pgfi_gate_t).clamp(min=0.25)
    return k_logits_t / temp.unsqueeze(-1)


def crf_forward_logZ(
    unary: torch.Tensor,
    k_logits: torch.Tensor,
    K: int,
    S: int,
    pgfi_gate: torch.Tensor | None = None,
    potts_beta: float = 0.0,
    pgfi_temp_reduction: float = 0.35,
) -> torch.Tensor:
    N, T, _ = unary.shape
    cls, valid, nonzero, neg_inf = get_crf_cache(K, S, unary.device, unary.dtype)
    alpha = unary[:, 0, :]
    for t in range(1, T):
        kt = _apply_pgfi_temperature(k_logits[:, t, :], None if pgfi_gate is None else pgfi_gate[:, t], pgfi_temp_reduction)
        trans = build_trans(kt, cls, valid, nonzero, neg_inf, potts_beta)
        scores = alpha.unsqueeze(-1) + trans
        alpha = torch.logsumexp(scores, dim=1) + unary[:, t, :]
    return torch.logsumexp(alpha, dim=-1)


def crf_score_path(
    unary: torch.Tensor,
    k_logits: torch.Tensor,
    z_path: torch.Tensor,
    K: int,
    pgfi_gate: torch.Tensor | None = None,
    potts_beta: float = 0.0,
    pgfi_temp_reduction: float = 0.35,
) -> torch.Tensor:
    N, T, _ = unary.shape
    score = unary[torch.arange(N, device=unary.device), 0, z_path[:, 0]]
    for t in range(1, T):
        z_prev = z_path[:, t - 1]
        z_curr = z_path[:, t]
        delta = (z_curr - z_prev).clamp(-K, K)
        k_cls = (delta + K).clamp(0, 2 * K)
        kt = _apply_pgfi_temperature(k_logits[:, t, :], None if pgfi_gate is None else pgfi_gate[:, t], pgfi_temp_reduction)
        trans_score = kt[torch.arange(N, device=unary.device), k_cls]
        if potts_beta > 0:
            trans_score = trans_score - potts_beta * (delta != 0).to(trans_score.dtype)
        score = score + trans_score + unary[torch.arange(N, device=unary.device), t, z_curr]
    return score


@torch.no_grad()
def crf_viterbi_decode(
    unary: torch.Tensor,
    k_logits: torch.Tensor,
    K: int,
    S: int,
    pgfi_gate: torch.Tensor | None = None,
    potts_beta: float = 0.0,
    pgfi_temp_reduction: float = 0.35,
) -> torch.Tensor:
    N, T, _ = unary.shape
    cls, valid, nonzero, neg_inf = get_crf_cache(K, S, unary.device, unary.dtype)
    dp = unary[:, 0, :]
    backp: list[torch.Tensor] = []
    for t in range(1, T):
        kt = _apply_pgfi_temperature(k_logits[:, t, :], None if pgfi_gate is None else pgfi_gate[:, t], pgfi_temp_reduction)
        trans = build_trans(kt, cls, valid, nonzero, neg_inf, potts_beta)
        scores = dp.unsqueeze(-1) + trans
        best_prev = torch.argmax(scores, dim=1)
        dp = torch.max(scores, dim=1).values + unary[:, t, :]
        backp.append(best_prev)
    zT = torch.argmax(dp, dim=-1)
    z = [zT]
    for t in reversed(range(T - 1)):
        z_prev = backp[t][torch.arange(N, device=unary.device), z[-1]]
        z.append(z_prev)
    return torch.stack(list(reversed(z)), dim=1)
