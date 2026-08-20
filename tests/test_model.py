import torch

from modulo_eeg.config import Config
from modulo_eeg.graph import build_knn_graph_laplacian, emotiv_epoc_positions
from modulo_eeg.model import HybridCRFModel


def test_model_forward_shapes_cpu():
    cfg = Config(tcn_hidden=16, tcn_layers=2, n_ch=14, z_max_cap=6)
    A, _ = build_knn_graph_laplacian(emotiv_epoc_positions(), cfg.k_knn)
    model = HybridCRFModel(cfg, A)

    feat = torch.randn(2, 14, 8, 5)
    p = torch.rand(2, 14, 8)
    lam = torch.tensor([0.3, 0.3])

    k_logits, z_logits, g, r, film_reg, z_hard, z_cap = model(feat, p, lam, device="cpu", decode=True)
    assert k_logits.shape == (2, 14, 8, 2 * cfg.K_jump + 1)
    assert z_logits.shape == (2, 14, 8, cfg.z_max_cap + 1)
    assert g.shape == (2, 14, 8)
    assert r.shape == (2, 14, 8)
    assert film_reg.ndim == 0
    assert z_hard.shape == (2, 14, 8)
    assert isinstance(z_cap, int)
