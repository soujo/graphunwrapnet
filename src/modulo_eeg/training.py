from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .crf import crf_forward_logZ, crf_score_path
from .io_utils import append_csv_row, write_json
from .metrics import (
    accuracy_from_logits,
    ccc_gate_loss,
    k_to_class,
    pearsonr_torch,
    pgfi_target_from_feat,
    z_accuracy,
)
from .schedule import get_weights_and_potts


def train_one_epoch(model, loader, opt, scaler, cfg: Config, device: str, ce_weight=None, ep: int = 0) -> dict[str, float]:
    model.train()
    total = {"loss": 0.0, "l1": 0.0, "mse": 0.0, "r": 0.0, "acc_k": 0.0, "acc_z": 0.0}
    n_batches = 0

    w_crf, w_kce, w_x, w_dx, potts_beta = get_weights_and_potts(cfg, ep)

    accz_sum = 0.0
    r_sum = 0.0
    vz_batches = 0

    for bi, batch in enumerate(loader):
        feat = batch["feat"].to(device, non_blocking=True)
        p = batch["p"].to(device, non_blocking=True)
        x_gt = batch["x_gt"].to(device, non_blocking=True)
        k_gt = batch["k"].to(device, non_blocking=True).long()
        z_gt = batch["z"].to(device, non_blocking=True).long()
        lam = batch["lam"].to(device, non_blocking=True).float()

        k_logits, z_logits, g, r, film_reg, _, z_cap = model(feat, p, lam, device=device, potts_beta=potts_beta, decode=False)

        pgfi_tgt = pgfi_target_from_feat(feat, lam)
        pgfi_loss = F.mse_loss(g, pgfi_tgt)
        cccg = ccc_gate_loss(g)

        k_cls = k_to_class(k_gt, cfg.K_jump).long()
        ce_per = F.cross_entropy(
            k_logits.reshape(-1, 2 * cfg.K_jump + 1),
            k_cls.reshape(-1),
            weight=ce_weight,
            reduction="none",
        ).view_as(k_cls)
        w_boundary = 1.0 + cfg.pgfi_boundary_weight * pgfi_tgt
        k_ce = (ce_per * w_boundary).mean()

        B, C, T = z_gt.shape
        N = B * C
        S = z_cap + 1
        unary = z_logits[:, :, :, :S].reshape(N, T, S)
        klog = k_logits.reshape(N, T, 2 * cfg.K_jump + 1)
        gate = g.reshape(N, T)
        z_path = z_gt.clamp(0, z_cap).reshape(N, T)

        if w_crf > 0:
            logZ = crf_forward_logZ(
                unary,
                klog,
                cfg.K_jump,
                S,
                pgfi_gate=gate,
                potts_beta=potts_beta,
                pgfi_temp_reduction=cfg.pgfi_temp_reduction,
            )
            path_score = crf_score_path(
                unary,
                klog,
                z_path,
                cfg.K_jump,
                pgfi_gate=gate,
                potts_beta=potts_beta,
                pgfi_temp_reduction=cfg.pgfi_temp_reduction,
            )
            crf_nll = (logZ - path_score).mean()
        else:
            crf_nll = torch.zeros((), device=device)

        z_prob = torch.softmax(z_logits[:, :, :, :S], dim=-1)
        z_vals = torch.arange(0, S, device=device).view(1, 1, 1, S).float()
        z_soft = torch.sum(z_prob * z_vals, dim=-1)

        lam_t = lam.view(-1, 1, 1)
        x_soft = lam_t * z_soft + p + r
        l1 = F.l1_loss(x_soft, x_gt)
        mse = F.mse_loss(x_soft, x_gt)

        dx_soft = x_soft[:, :, 1:] - x_soft[:, :, :-1]
        dx_gt = x_gt[:, :, 1:] - x_gt[:, :, :-1]
        dx_l1 = F.l1_loss(dx_soft, dx_gt)

        r_reg = (r**2).mean()

        loss = (
            w_crf * crf_nll
            + w_kce * k_ce
            + cfg.w_pgfi * pgfi_loss
            + cfg.w_ccc_g * cccg
            + w_x * l1
            + w_dx * dx_l1
            + cfg.w_film_reg * film_reg
            + cfg.w_rreg * r_reg
        )

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if cfg.grad_clip is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            acc_k = accuracy_from_logits(k_logits, k_cls)
            total["acc_k"] += float(acc_k.item())

            z_hat_fast = torch.argmax(z_logits[:, :, :, :S], dim=-1)
            acc_z_fast = z_accuracy(z_hat_fast.long(), z_gt.clamp(0, z_cap))
            total["acc_z"] += float(acc_z_fast.item())

            rr_fast = pearsonr_torch(x_soft, x_gt)
            total["r"] += float(rr_fast.item())

        if cfg.train_viterbi_every is not None and cfg.train_viterbi_every > 0 and bi % cfg.train_viterbi_every == 0:
            with torch.no_grad():
                _, _, _, r2, _, z_hard, z_cap2 = model(feat, p, lam, device=device, potts_beta=potts_beta, decode=True)
                x_hard = lam_t * z_hard.float() + p + r2
                rr = pearsonr_torch(x_hard, x_gt)
                az = z_accuracy(z_hard.long(), z_gt.clamp(0, z_cap2))
                accz_sum += float(az.item())
                r_sum += float(rr.item())
                vz_batches += 1

        total["loss"] += float(loss.item())
        total["l1"] += float(l1.item())
        total["mse"] += float(mse.item())
        n_batches += 1

    if vz_batches > 0:
        total["acc_z"] = accz_sum / vz_batches
        total["r"] = r_sum / vz_batches
    else:
        total["acc_z"] /= max(1, n_batches)
        total["r"] /= max(1, n_batches)

    total["loss"] /= max(1, n_batches)
    total["l1"] /= max(1, n_batches)
    total["mse"] /= max(1, n_batches)
    total["acc_k"] /= max(1, n_batches)
    return total


@torch.no_grad()
def eval_one_epoch(model, loader, cfg: Config, device: str, ce_weight=None, ep: int = 0) -> dict[str, float]:
    model.eval()
    total = {"loss": 0.0, "l1": 0.0, "mse": 0.0, "r": 0.0, "acc_k": 0.0, "acc_z": 0.0}
    n_batches = 0

    w_crf, w_kce, w_x, w_dx, potts_beta = get_weights_and_potts(cfg, ep)

    for batch in loader:
        feat = batch["feat"].to(device, non_blocking=True)
        p = batch["p"].to(device, non_blocking=True)
        x_gt = batch["x_gt"].to(device, non_blocking=True)
        k_gt = batch["k"].to(device, non_blocking=True).long()
        z_gt = batch["z"].to(device, non_blocking=True).long()
        lam = batch["lam"].to(device, non_blocking=True).float()

        k_logits, z_logits, g, r, film_reg, z_hard, z_cap = model(feat, p, lam, device=device, potts_beta=potts_beta, decode=True)

        pgfi_tgt = pgfi_target_from_feat(feat, lam)
        pgfi_loss = F.mse_loss(g, pgfi_tgt)
        cccg = ccc_gate_loss(g)

        k_cls = k_to_class(k_gt, cfg.K_jump).long()
        ce_per = F.cross_entropy(
            k_logits.reshape(-1, 2 * cfg.K_jump + 1),
            k_cls.reshape(-1),
            weight=ce_weight,
            reduction="none",
        ).view_as(k_cls)
        w_boundary = 1.0 + cfg.pgfi_boundary_weight * pgfi_tgt
        k_ce = (ce_per * w_boundary).mean()

        B, C, T = z_gt.shape
        N = B * C
        S = z_cap + 1
        unary = z_logits[:, :, :, :S].reshape(N, T, S)
        klog = k_logits.reshape(N, T, 2 * cfg.K_jump + 1)
        gate = g.reshape(N, T)
        z_path = z_gt.clamp(0, z_cap).reshape(N, T)

        if w_crf > 0:
            logZ = crf_forward_logZ(
                unary,
                klog,
                cfg.K_jump,
                S,
                pgfi_gate=gate,
                potts_beta=potts_beta,
                pgfi_temp_reduction=cfg.pgfi_temp_reduction,
            )
            path_score = crf_score_path(
                unary,
                klog,
                z_path,
                cfg.K_jump,
                pgfi_gate=gate,
                potts_beta=potts_beta,
                pgfi_temp_reduction=cfg.pgfi_temp_reduction,
            )
            crf_nll = (logZ - path_score).mean()
        else:
            crf_nll = torch.zeros((), device=device)

        z_prob = torch.softmax(z_logits[:, :, :, :S], dim=-1)
        z_vals = torch.arange(0, S, device=device).view(1, 1, 1, S).float()
        z_soft = torch.sum(z_prob * z_vals, dim=-1)

        lam_t = lam.view(-1, 1, 1)
        x_soft = lam_t * z_soft + p + r

        l1 = F.l1_loss(x_soft, x_gt)
        mse = F.mse_loss(x_soft, x_gt)

        dx_soft = x_soft[:, :, 1:] - x_soft[:, :, :-1]
        dx_gt = x_gt[:, :, 1:] - x_gt[:, :, :-1]
        dx_l1 = F.l1_loss(dx_soft, dx_gt)

        r_reg = (r**2).mean()

        loss = (
            w_crf * crf_nll
            + w_kce * k_ce
            + cfg.w_pgfi * pgfi_loss
            + cfg.w_ccc_g * cccg
            + w_x * l1
            + w_dx * dx_l1
            + cfg.w_film_reg * film_reg
            + cfg.w_rreg * r_reg
        )

        x_hard = lam_t * z_hard.float() + p + r
        rr = pearsonr_torch(x_hard, x_gt)
        acc_k = accuracy_from_logits(k_logits, k_cls)
        acc_z = z_accuracy(z_hard.long(), z_gt.clamp(0, z_cap))

        total["loss"] += float(loss.item())
        total["l1"] += float(l1.item())
        total["mse"] += float(mse.item())
        total["r"] += float(rr.item())
        total["acc_k"] += float(acc_k.item())
        total["acc_z"] += float(acc_z.item())
        n_batches += 1

    for k in total:
        total[k] /= max(1, n_batches)
    return total


@torch.no_grad()
def debug_test_checks(model, test_loader, lam_value: float, out_dir: Path, cfg: Config, device: str) -> None:
    model.eval()
    all_r = []
    all_accz = []
    all_nan = 0
    all_sat_z = 0

    ZH, ZG, XH, XG = [], [], [], []
    for batch in test_loader:
        feat = batch["feat"].to(device, non_blocking=True)
        p = batch["p"].to(device, non_blocking=True)
        x_gt = batch["x_gt"].to(device, non_blocking=True)
        z_gt = batch["z"].to(device, non_blocking=True).long()
        lam = batch["lam"].to(device, non_blocking=True).float()

        _, _, _, r, _, z_hard, z_cap = model(feat, p, lam, device=device, potts_beta=cfg.potts_beta, decode=True)
        lam_t = lam.view(-1, 1, 1)
        x_hard = lam_t * z_hard.float() + p + r

        if not torch.isfinite(x_hard).all():
            all_nan += int((~torch.isfinite(x_hard)).sum().item())

        all_sat_z += int((z_hard == z_cap).sum().item())

        rr = pearsonr_torch(x_hard, x_gt).item()
        az = z_accuracy(z_hard.long(), z_gt.clamp(0, z_cap)).item()
        all_r.append(rr)
        all_accz.append(az)

        if cfg.save_test_preds:
            ZH.append(z_hard.detach().cpu())
            ZG.append(z_gt.detach().cpu())
            XH.append(x_hard.detach().cpu())
            XG.append(x_gt.detach().cpu())

    dbg = {
        "lam": float(lam_value),
        "mean_test_r_batch": float(np.mean(all_r)) if len(all_r) else None,
        "mean_test_accz_batch": float(np.mean(all_accz)) if len(all_accz) else None,
        "nonfinite_count": int(all_nan),
        "zcap_saturation_count": int(all_sat_z),
        "note": "Batch means; saturation counts are raw element counts across test tensors.",
    }
    write_json(out_dir / f"test_debug_lam{lam_value}.json", dbg)

    if cfg.save_test_preds and len(ZH):
        ZH_np = torch.cat(ZH, dim=0).numpy()
        ZG_np = torch.cat(ZG, dim=0).numpy()
        XH_np = torch.cat(XH, dim=0).numpy()
        XG_np = torch.cat(XG, dim=0).numpy()
        np.savez_compressed(out_dir / f"test_preds_lam{lam_value}.npz", z_hard=ZH_np, z_gt=ZG_np, x_hard=XH_np, x_gt=XG_np)


def save_checkpoint(model, cfg: Config, lam: float, best_ep: int, best_val: float, weights: torch.Tensor, split_sids: dict[str, list[int]], te: dict[str, float], model_path: Path) -> None:
    torch.save(
        {
            "lam": lam,
            "cfg": asdict(cfg),
            "best_ep": best_ep,
            "best_val_score": best_val,
            "state_dict": model.state_dict(),
            "k_class_weights": weights.detach().cpu(),
            "split_sids": split_sids,
            "test_metrics": te,
        },
        model_path,
    )


def write_epoch_metrics(csv_path: Path, lam: float, ep: int, tr: dict[str, float], va: dict[str, float], is_best: bool) -> None:
    header = ["lam", "ep", "split", "loss", "acc_k", "acc_z", "l1", "mse", "r", "best_flag"]
    append_csv_row(
        csv_path,
        header,
        {
            "lam": lam,
            "ep": ep,
            "split": "train",
            "loss": tr["loss"],
            "acc_k": tr["acc_k"],
            "acc_z": tr["acc_z"],
            "l1": tr["l1"],
            "mse": tr["mse"],
            "r": tr["r"],
            "best_flag": int(is_best),
        },
    )
    append_csv_row(
        csv_path,
        header,
        {
            "lam": lam,
            "ep": ep,
            "split": "val",
            "loss": va["loss"],
            "acc_k": va["acc_k"],
            "acc_z": va["acc_z"],
            "l1": va["l1"],
            "mse": va["mse"],
            "r": va["r"],
            "best_flag": int(is_best),
        },
    )
