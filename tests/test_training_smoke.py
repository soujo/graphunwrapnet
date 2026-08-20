import torch
from torch.utils.data import DataLoader, Dataset

from modulo_eeg.config import Config
from modulo_eeg.graph import build_knn_graph_laplacian, emotiv_epoc_positions
from modulo_eeg.metrics import compute_k_class_weights_from_tensor
from modulo_eeg.model import HybridCRFModel
from modulo_eeg.training import eval_one_epoch, train_one_epoch


class TinyDataset(Dataset):
    def __init__(self, n=4, C=14, T=8, lam=0.3):
        self.samples = []
        for sid in range(n):
            z = torch.randint(low=0, high=3, size=(C, T))
            k = torch.zeros_like(z)
            k[:, 1:] = z[:, 1:] - z[:, :-1]
            p = torch.rand(C, T) * lam
            x_gt = lam * z.float() + p
            feat = torch.randn(C, T, 5)
            self.samples.append({
                "feat": feat,
                "k": k,
                "z": z,
                "x_gt": x_gt,
                "p": p,
                "lam": torch.tensor(lam, dtype=torch.float32),
                "sid": sid,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def test_train_and_eval_smoke_cpu():
    cfg = Config(
        epochs=1,
        batch_size=2,
        tcn_hidden=16,
        tcn_layers=2,
        num_workers=0,
        train_viterbi_every=1,
        n_ch=14,
    )
    A, _ = build_knn_graph_laplacian(emotiv_epoc_positions(), cfg.k_knn)
    model = HybridCRFModel(cfg, A)
    ds = TinyDataset(n=4, C=14, T=8, lam=0.3)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    weights = compute_k_class_weights_from_tensor(torch.stack([s["k"] for s in ds.samples]), cfg.K_jump)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    tr = train_one_epoch(model, loader, opt, scaler, cfg=cfg, device="cpu", ce_weight=weights, ep=0)
    va = eval_one_epoch(model, loader, cfg=cfg, device="cpu", ce_weight=weights, ep=0)

    for metrics in (tr, va):
        assert set(metrics.keys()) == {"loss", "l1", "mse", "r", "acc_k", "acc_z"}
        for value in metrics.values():
            assert isinstance(value, float)
