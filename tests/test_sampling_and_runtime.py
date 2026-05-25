from __future__ import annotations

import numpy as np

from assert_kth.data.sample_activations import filter_duplicate_contexts, select_diverse_indices
from assert_kth.utils.runtime import ActivationBundle, context_window, normalize_rows, train_val_split


def test_context_window_is_bounded_and_deterministic() -> None:
    tokens = ["The", "_model", "_tracks", "_meaning", "."]

    assert context_window(tokens, idx=0, radius=2) == "The_model_tracks"
    assert context_window(tokens, idx=3, radius=1) == "_tracks_meaning."


def test_normalize_rows_handles_nonzero_vectors() -> None:
    values = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    normalized = normalize_rows(values)

    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), np.ones(2), atol=1e-6)


def test_train_val_split_is_reproducible() -> None:
    split_a = train_val_split(10, 0.2, seed=7)
    split_b = train_val_split(10, 0.2, seed=7)

    np.testing.assert_array_equal(split_a[0], split_b[0])
    np.testing.assert_array_equal(split_a[1], split_b[1])


def test_filter_duplicate_contexts_keeps_first_occurrence() -> None:
    bundle = ActivationBundle(
        activations=np.zeros((3, 2), dtype=np.float32),
        layers=np.array([0, 0, 1]),
        token_ids=np.array([10, 10, 10]),
        positions=np.array([0, 1, 2]),
        texts=["a", "a", "a"],
        tokens=["x", "x", "x"],
        contexts=["same", "same", "same"],
    )

    np.testing.assert_array_equal(filter_duplicate_contexts(bundle), np.array([0, 2]))


def test_select_diverse_indices_respects_requested_count(monkeypatch) -> None:
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(20, 4)).astype(np.float32)

    selected = select_diverse_indices(vectors, num_samples=6, clustering_k=3, seed=7)

    assert selected.shape == (6,)
    assert len(set(selected.tolist())) == 6


def test_select_diverse_indices_handles_duplicate_vectors_without_warning() -> None:
    vectors = np.zeros((20, 4), dtype=np.float32)

    selected = select_diverse_indices(vectors, num_samples=6, clustering_k=8, seed=7)

    assert selected.shape == (6,)
    assert len(set(selected.tolist())) == 6
