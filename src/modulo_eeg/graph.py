from __future__ import annotations

import numpy as np


def emotiv_epoc_positions() -> np.ndarray:
    return np.array(
        [
            [-0.3, 0.9],
            [-0.8, 0.6],
            [-0.4, 0.6],
            [-0.7, 0.2],
            [-1.0, 0.0],
            [-0.8, -0.4],
            [-0.3, -0.8],
            [0.3, -0.8],
            [0.8, -0.4],
            [1.0, 0.0],
            [0.7, 0.2],
            [0.4, 0.6],
            [0.8, 0.6],
            [0.3, 0.9],
        ],
        dtype=np.float32,
    )


def build_knn_graph_laplacian(pos: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_ch = pos.shape[0]
    d2 = np.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nbrs = np.argsort(d2, axis=1)[:, :k]
    adjacency = np.zeros((n_ch, n_ch), dtype=np.float32)
    for i in range(n_ch):
        for j in nbrs[i]:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0
    deg = np.sum(adjacency, axis=1)
    laplacian = np.diag(deg) - adjacency
    return adjacency, laplacian
