import numpy as np

from modulo_eeg.graph import build_knn_graph_laplacian, emotiv_epoc_positions


def test_graph_shapes_and_symmetry():
    pos = emotiv_epoc_positions()
    A, L = build_knn_graph_laplacian(pos, k=3)
    assert A.shape == (14, 14)
    assert L.shape == (14, 14)
    assert np.allclose(A, A.T)
