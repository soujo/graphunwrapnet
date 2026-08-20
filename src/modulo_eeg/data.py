from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import Config


def load_subject_files(data_dir: str) -> dict[int, dict[str, Path]]:
    path = Path(data_dir)
    hi_files = sorted(path.glob("sub*_hi.txt"))
    lo_files = sorted(path.glob("sub*_lo.txt"))
    assert len(hi_files) > 0, f"No sub*_hi.txt found in {path}"
    assert len(lo_files) > 0, f"No sub*_lo.txt found in {path}"

    def sid_from_name(name: str) -> int:
        match = re.search(r"sub(\d+)_", name)
        assert match, f"Bad filename: {name}"
        return int(match.group(1))

    hi_map = {sid_from_name(file.name): file for file in hi_files}
    lo_map = {sid_from_name(file.name): file for file in lo_files}
    sids = sorted(set(hi_map.keys()).intersection(lo_map.keys()))
    assert len(sids) > 0, "No matching hi/lo subject pairs found."
    return {sid: {"hi": hi_map[sid], "lo": lo_map[sid]} for sid in sids}


def load_subject_eeg(hi_path: Path, lo_path: Path, n_ch: int) -> np.ndarray:
    hi = np.loadtxt(hi_path)
    lo = np.loadtxt(lo_path)
    assert hi.ndim == 2 and lo.ndim == 2
    assert hi.shape[1] == n_ch and lo.shape[1] == n_ch, f"Expected {n_ch} channels"
    x = np.vstack([hi, lo]).astype(np.float32)
    assert np.isfinite(x).all(), "NaN/Inf in EEG"
    return x


def segment_nonoverlap(x: np.ndarray, seg_len: int) -> np.ndarray:
    total = x.shape[0]
    nseg = total // seg_len
    x = x[: nseg * seg_len]
    return x.reshape(nseg, seg_len, x.shape[1])


def normalize_robust_sigmoid_per_subject(x: np.ndarray, alpha: float, eps: float) -> np.ndarray:
    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True)
    xz = (x - med) / (mad + eps)
    x01 = 1.0 / (1.0 + np.exp(-alpha * xz))
    return x01.astype(np.float32)


def modulo_wrap(x: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.mod(x, lam).astype(np.float32)
    z = np.floor(x / lam).astype(np.int64)
    return p, z


def z_to_k(z: np.ndarray) -> np.ndarray:
    k = np.zeros_like(z, dtype=np.int64)
    k[1:] = z[1:] - z[:-1]
    return k


def make_features(p: np.ndarray, lam: float) -> np.ndarray:
    dp = np.zeros_like(p, dtype=np.float32)
    dp[1:] = p[1:] - p[:-1]
    b = np.minimum(p, lam - p).astype(np.float32)
    phi = (2.0 * np.pi / lam) * p
    s = np.sin(phi).astype(np.float32)
    c = np.cos(phi).astype(np.float32)
    feat = np.stack([p, dp, b, s, c], axis=-1)
    feat = np.transpose(feat, (1, 0, 2))
    return feat


class STEWModuloDatasetCached(Dataset):
    def __init__(self, data_dir: str, sids: list[int], lam: float, cfg: Config):
        self.cfg = cfg
        self.sub_files = load_subject_files(data_dir)
        self.sids = sids
        self.lam = float(lam)

        feats: list[torch.Tensor] = []
        ks: list[torch.Tensor] = []
        zs: list[torch.Tensor] = []
        xgts: list[torch.Tensor] = []
        ps: list[torch.Tensor] = []
        sids_out: list[int] = []

        for sid in self.sids:
            x = load_subject_eeg(self.sub_files[sid]["hi"], self.sub_files[sid]["lo"], n_ch=cfg.n_ch)
            x = normalize_robust_sigmoid_per_subject(x, alpha=cfg.robust_alpha, eps=cfg.mad_eps)
            segs = segment_nonoverlap(x, cfg.seg_len)

            for seg in segs:
                p, z = modulo_wrap(seg, self.lam)
                k = z_to_k(z)
                feat = make_features(p, self.lam)

                feats.append(torch.from_numpy(feat).float())
                ks.append(torch.from_numpy(k.T).long())
                zs.append(torch.from_numpy(z.T).long())
                xgts.append(torch.from_numpy(seg.T.astype(np.float32)))
                ps.append(torch.from_numpy(p.T.astype(np.float32)))
                sids_out.append(sid)

        self.feat = torch.stack(feats, dim=0)
        self.k = torch.stack(ks, dim=0)
        self.z = torch.stack(zs, dim=0)
        self.x_gt = torch.stack(xgts, dim=0)
        self.p = torch.stack(ps, dim=0)
        self.sid = sids_out
        self.lam_tensor = torch.full((len(self.sid),), self.lam, dtype=torch.float32)

        print(f"[CachedDataset] lam={self.lam} samples={len(self.sid)} feat={tuple(self.feat.shape)}")

    def __len__(self) -> int:
        return self.feat.shape[0]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "feat": self.feat[idx],
            "k": self.k[idx],
            "z": self.z[idx],
            "x_gt": self.x_gt[idx],
            "p": self.p[idx],
            "lam": self.lam_tensor[idx],
            "sid": self.sid[idx],
        }


def make_dataloader(dataset: Dataset, batch_size: int, shuffle: bool, cfg: Config) -> DataLoader:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": cfg.num_workers,
        "pin_memory": True,
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(dataset, **kwargs)
