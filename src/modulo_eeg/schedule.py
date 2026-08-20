from __future__ import annotations

from .config import Config


def ramp01(cfg: Config, ep: int) -> float:
    if ep < cfg.pretrain_epochs:
        return 0.0
    t = ep - cfg.pretrain_epochs + 1
    return float(min(1.0, t / max(1, cfg.ramp_epochs)))


def get_weights_and_potts(cfg: Config, ep: int) -> tuple[float, float, float, float, float]:
    a = ramp01(cfg, ep)
    w_crf = cfg.pre_w_crf + a * (cfg.w_crf - cfg.pre_w_crf)
    w_x = cfg.pre_w_x + a * (cfg.w_x - cfg.pre_w_x)
    w_dx = cfg.pre_w_dx + a * (cfg.w_dx - cfg.pre_w_dx)
    w_kce = cfg.pre_w_kce + a * (cfg.w_kce - cfg.pre_w_kce)
    potts = a * cfg.potts_beta
    return w_crf, w_kce, w_x, w_dx, potts
