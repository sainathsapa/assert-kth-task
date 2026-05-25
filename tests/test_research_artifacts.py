from __future__ import annotations

from pathlib import Path

import numpy as np

from assert_kth.utils.research import directory_fingerprint, flatten_metrics, prompt_perturbations
from assert_kth.visualization.interactive_graphs import detect_semantic_clusters


def test_directory_fingerprint_reports_local_artifact_state(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("research artifact", encoding="utf-8")

    fingerprint = directory_fingerprint(tmp_path)

    assert fingerprint["exists"] is True
    assert fingerprint["file_count"] == 1
    assert fingerprint["total_bytes"] > 0
    assert fingerprint["metadata_sha256"]


def test_flatten_metrics_produces_exportable_rows() -> None:
    rows = flatten_metrics({"language": {"overall": {"fve": 0.1, "mse": 2.0}}})

    assert rows == [{"method": "language", "fve": 0.1, "mse": 2.0}]


def test_prompt_perturbations_are_deterministic() -> None:
    variants = prompt_perturbations("A,  B.")

    assert variants["lowercase"] == "a,  b."
    assert variants["punctuation_removed"] == "A  B"
    assert variants["whitespace_collapsed"] == "A, B."


def test_detect_semantic_clusters_handles_duplicate_embeddings() -> None:
    embeddings = np.zeros((10, 3), dtype=np.float32)

    labels = detect_semantic_clusters(embeddings, n_clusters=8)

    np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))
