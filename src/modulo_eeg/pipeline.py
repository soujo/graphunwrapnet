from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config, resolve_device, seed_everything
from .data import STEWModuloDatasetCached, load_subject_files, make_dataloader
from .graph import build_knn_graph_laplacian, emotiv_epoc_positions
from .io_utils import make_run_dir, write_json
from .metrics import compute_k_class_weights_from_tensor
from .model import HybridCRFModel
from .training import debug_test_checks, eval_one_epoch, save_checkpoint, train_one_epoch, write_epoch_metrics


def build_fixed_split(all_sids: list[int]) -> dict[str, list[int]]:
    n_test = max(7, int(0.15 * len(all_sids)))
    n_val = max(7, int(0.15 * len(all_sids)))
    return {
        "test": all_sids[:n_test],
        "val": all_sids[n_test : n_test + n_val],
        "train": all_sids[n_test + n_val :],
    }


def run_lambda(lam: float, split_sids: dict[str, list[int]], out_dir: Path, cfg: Config, device: str, adjacency) -> dict[str, float]:
    train_sids = split_sids["train"]
    val_sids = split_sids["val"]
    test_sids = split_sids["test"]

    print(f"Split (train/val/test): {len(train_sids)} / {len(val_sids)} / {len(test_sids)} | lam={lam}")

    train_ds = STEWModuloDatasetCached(cfg.data_dir, train_sids, lam=lam, cfg=cfg)
    val_ds = STEWModuloDatasetCached(cfg.data_dir, val_sids, lam=lam, cfg=cfg)
    test_ds = STEWModuloDatasetCached(cfg.data_dir, test_sids, lam=lam, cfg=cfg)

    train_loader = make_dataloader(train_ds, batch_size=cfg.batch_size, shuffle=True, cfg=cfg)
    val_loader = make_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False, cfg=cfg)
    test_loader = make_dataloader(test_ds, batch_size=cfg.batch_size, shuffle=False, cfg=cfg)

    w = compute_k_class_weights_from_tensor(train_ds.k, cfg.K_jump).to(device)
    print("k class weights:", w.detach().cpu().numpy().round(3))

    model = HybridCRFModel(cfg, adjacency).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_val = -1e9
    best_state = None
    best_ep = -1

    csv_path = out_dir / "metrics_epoch.csv"

    for ep in range(cfg.epochs):
        tr = train_one_epoch(model, train_loader, opt, scaler, cfg=cfg, device=device, ce_weight=w, ep=ep)
        va = eval_one_epoch(model, val_loader, cfg=cfg, device=device, ce_weight=w, ep=ep)

        score = va["acc_z"] if cfg.select_by == "acc_z" else -va["loss"]
        is_best = False
        if score > best_val:
            best_val = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            is_best = True

        if (ep % 5 == 0) or (ep == cfg.epochs - 1):
            print(
                f"ep {ep:03d} | "
                f"train: loss {tr['loss']:.4f} acc_k {tr['acc_k']:.3f} acc_z {tr['acc_z']:.3f} "
                f"L1 {tr['l1']:.4f} R {tr['r']:.3f} | "
                f"val: loss {va['loss']:.4f} acc_k {va['acc_k']:.3f} acc_z {va['acc_z']:.3f} "
                f"L1 {va['l1']:.4f} R {va['r']:.3f}"
            )

        if cfg.save_epoch_metrics:
            write_epoch_metrics(csv_path, lam=lam, ep=ep, tr=tr, va=va, is_best=is_best)

        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)

    te = eval_one_epoch(model, test_loader, cfg=cfg, device=device, ce_weight=w, ep=cfg.epochs)
    print(
        f"[TEST lam={lam}] "
        f"acc_k {te['acc_k']:.3f} acc_z {te['acc_z']:.3f} "
        f"L1 {te['l1']:.4f} MSE {te['mse']:.4f} R {te['r']:.3f}"
    )

    model_path = out_dir / f"model_best_lam{lam}.pt"
    save_checkpoint(model, cfg, lam, best_ep, best_val, w, split_sids, te, model_path)
    debug_test_checks(model, test_loader, lam_value=lam, out_dir=out_dir, cfg=cfg, device=device)
    return te


def run_all_lambdas(cfg: Config) -> Path:
    device = resolve_device()
    print("device:", device)
    seed_everything(cfg.seed)

    pos = emotiv_epoc_positions()
    adjacency, laplacian = build_knn_graph_laplacian(pos, cfg.k_knn)
    print("Channel graph: A nnz =", int(adjacency.sum()), "L shape =", laplacian.shape)

    out_dir = make_run_dir(cfg.run_root)

    sub_files = load_subject_files(cfg.data_dir)
    all_sids = sorted(sub_files.keys())
    random.shuffle(all_sids)
    split_sids = build_fixed_split(all_sids)
    write_json(out_dir / "splits.json", split_sids)

    summary = {"run_dir": str(out_dir), "device": device, "results": {}, "cfg": asdict(cfg)}

    for lam in cfg.lambdas:
        te = run_lambda(float(lam), split_sids=split_sids, out_dir=out_dir, cfg=cfg, device=device, adjacency=adjacency)
        summary["results"][str(lam)] = te

    write_json(out_dir / "metrics_summary.json", summary)
    print("\nSaved outputs to:", str(out_dir))
    return out_dir
