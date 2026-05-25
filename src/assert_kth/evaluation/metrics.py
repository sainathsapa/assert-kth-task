from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def mean_squared_error(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((x - y) ** 2))


def cosine_alignment(x: np.ndarray, y: np.ndarray) -> float:
    x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    y_norm = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12)
    return float(np.mean(np.sum(x_norm * y_norm, axis=1)))


def fraction_of_variance_explained(x: np.ndarray, y: np.ndarray) -> float:
    residual = np.mean(np.sum((x - y) ** 2, axis=1))
    centered = x - np.mean(x, axis=0, keepdims=True)
    total = np.mean(np.sum(centered**2, axis=1)) + 1e-12
    return float(1.0 - (residual / total))


def top_k_neighbors(x: np.ndarray, k: int) -> np.ndarray:
    sims = cosine_similarity(x, x)
    np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1)[:, :k]


def neighbor_preservation(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    x_neighbors = top_k_neighbors(x, k)
    y_neighbors = top_k_neighbors(y, k)
    overlaps = []
    for row_x, row_y in zip(x_neighbors, y_neighbors):
        overlaps.append(len(set(row_x.tolist()) & set(row_y.tolist())) / float(k))
    return float(np.mean(overlaps))


def grouped_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    groups: np.ndarray,
    neighbor_k: int,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if np.sum(mask) < max(3, neighbor_k + 1):
            continue
        x = original[mask]
        y = reconstructed[mask]
        results[str(group)] = {
            "fve": fraction_of_variance_explained(x, y),
            "cosine": cosine_alignment(x, y),
            "neighbor_preservation": neighbor_preservation(x, y, neighbor_k),
            "mse": mean_squared_error(x, y),
        }
    return results
