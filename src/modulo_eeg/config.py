from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(slots=True)
class Config:
    data_dir: str = "/path/to/your/dataset/folder"
    seg_len: int = 200
    n_ch: int = 14

    lambdas: tuple[float, ...] = (0.3, 0.25, 0.2)
    k_knn: int = 3
    K_jump: int = 4

    tcn_hidden: int = 96
    tcn_layers: int = 6
    dropout: float = 0.10

    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 5e-4
    epochs: int = 100
    seed: int = 0

    z_max_cap: int = 6

    w_pgfi: float = 0.15
    pgfi_temp_reduction: float = 0.35
    pgfi_boundary_weight: float = 2.0

    w_crf: float = 1.0
    w_kce: float = 0.25
    w_x: float = 0.25
    w_dx: float = 0.15

    pretrain_epochs: int = 10
    ramp_epochs: int = 20
    pre_w_crf: float = 0.0
    pre_w_kce: float = 0.50
    pre_w_x: float = 0.05
    pre_w_dx: float = 0.20

    potts_beta: float = 0.03

    robust_alpha: float = 1.5
    mad_eps: float = 1e-6

    film_enabled: bool = True
    film_hidden: int = 64
    film_scale: float = 0.05
    w_film_reg: float = 1e-4

    use_residual: bool = True
    r_scale: float = 0.03
    w_rreg: float = 0.01

    w_ccc_g: float = 0.04

    num_workers: int = 4
    prefetch_factor: int = 4
    grad_clip: float = 1.0
    train_viterbi_every: int = 4

    select_by: str = "acc_z"

    run_root: str = "/path/to/your/output/folder"
    save_test_preds: bool = True
    save_epoch_metrics: bool = True


DEFAULT_CONFIG = Config()


def resolve_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
