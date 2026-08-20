import numpy as np

from modulo_eeg.data import make_features, modulo_wrap, normalize_robust_sigmoid_per_subject, segment_nonoverlap, z_to_k


def test_segment_nonoverlap_shape():
    x = np.arange(24, dtype=np.float32).reshape(12, 2)
    segs = segment_nonoverlap(x, seg_len=3)
    assert segs.shape == (4, 3, 2)


def test_normalize_robust_sigmoid_range():
    x = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    y = normalize_robust_sigmoid_per_subject(x, alpha=1.5, eps=1e-6)
    assert y.dtype == np.float32
    assert np.all(y >= 0.0)
    assert np.all(y <= 1.0)


def test_modulo_wrap_and_k_and_features():
    x = np.array([[0.1, 0.6], [0.9, 1.1], [1.2, 0.2]], dtype=np.float32)
    lam = 0.5
    p, z = modulo_wrap(x, lam)
    k = z_to_k(z)
    feat = make_features(p, lam)

    assert p.shape == x.shape
    assert z.shape == x.shape
    assert k.shape == x.shape
    assert feat.shape == (2, 3, 5)
    assert np.all(p >= 0.0)
    assert np.all(p < lam + 1e-6)
