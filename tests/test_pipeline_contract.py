from __future__ import annotations

from assert_kth.pipeline import CANONICAL_STAGES, list_pipeline_callables


def test_canonical_pipeline_stage_order_is_explicit() -> None:
    assert list_pipeline_callables() == [
        "extract_activations",
        "sample_activations",
        "verbalize_activations",
        "embed_explanations",
        "train_language_reconstructor",
        "train_autoencoder_baseline",
        "train_random_projection_baseline",
        "evaluate",
    ]


def test_pipeline_stages_are_callable() -> None:
    for stage in CANONICAL_STAGES:
        assert callable(stage.function)
        assert stage.description
