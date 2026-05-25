from __future__ import annotations

import numpy as np

from assert_kth.evaluation.metrics import (
    cosine_alignment,
    fraction_of_variance_explained,
    grouped_metrics,
    mean_squared_error,
    neighbor_preservation,
    top_k_neighbors,
)


def test_reconstruction_metrics_are_exact_for_identical_arrays() -> None:
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    assert mean_squared_error(x, x) == 0.0
    assert cosine_alignment(x, x) > 0.999
    assert fraction_of_variance_explained(x, x) > 0.999
    assert neighbor_preservation(x, x, k=1) == 1.0


def test_top_k_neighbors_excludes_self() -> None:
    x = np.eye(4, dtype=np.float32)
    neighbors = top_k_neighbors(x, k=2)

    assert neighbors.shape == (4, 2)
    for row_id, row in enumerate(neighbors):
        assert row_id not in row.tolist()


def test_grouped_metrics_skips_undersized_groups() -> None:
    original = np.eye(6, dtype=np.float32)
    reconstructed = original.copy()
    groups = np.array(["a", "a", "b", "b", "b", "b"], dtype=object)

    metrics = grouped_metrics(original, reconstructed, groups, neighbor_k=2)

    assert "a" not in metrics
    assert "b" in metrics
