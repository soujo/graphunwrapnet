import torch

from modulo_eeg.crf import crf_viterbi_decode


def test_crf_viterbi_decode_prefers_constant_path():
    N, T, S = 1, 4, 3
    K = 1
    unary = torch.tensor([[[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    k_logits = torch.zeros(N, T, 2 * K + 1)
    z = crf_viterbi_decode(unary, k_logits, K=K, S=S)
    assert z.shape == (N, T)
    assert torch.equal(z, torch.zeros_like(z))
