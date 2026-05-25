from __future__ import annotations

import argparse
import logging
import os

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from assert_kth.utils.runtime import get_logger, load_activation_bundle, load_config, load_json, prepare_runtime_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def encode_texts(model_name: str, texts: list[str], logger: logging.Logger | None = None) -> np.ndarray:
    """Embed text with a sentence-transformer, falling back to TF-IDF offline."""
    try:
        # Sentence-transformer embeddings are the semantic bottleneck. The
        # fallback below is intentionally weaker and is retained only to keep
        # artifact review possible when the model cache is unavailable.
        cache_folder = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        if logger:
            logger.info("Loading sentence-transformer '%s' from cache folder: %s", model_name, cache_folder)
        model = SentenceTransformer(model_name, cache_folder=cache_folder)
        return model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    except Exception as exc:
        # TF-IDF keeps the experiment runnable offline, but it is a weaker semantic
        # bottleneck than the intended sentence-transformer model.
        if logger:
            logger.warning("Sentence-transformer loading failed (%s); falling back to deterministic TF-IDF", exc)
        vectorizer = TfidfVectorizer(max_features=512)
        return vectorizer.fit_transform(texts).toarray().astype(np.float32)


def run(config: dict) -> None:
    """Encode explanations and raw contexts for language-bottleneck baselines."""
    prepare_runtime_environment(config)
    logger = get_logger("embed")
    explanations = load_json(config["paths"]["explanations_json"])
    bundle = load_activation_bundle(config["paths"]["sampled_npz"])
    logger.info("Loaded %d explanations and %d sampled activations", len(explanations), len(bundle.activations))

    # The same encoder is used for both the explanation bottleneck and the
    # context-only baseline so the comparison isolates the text content itself.
    explanation_texts = [row["explanation"] for row in explanations]
    context_texts = [row["context"] for row in explanations]
    logger.info("Encoding explanation texts with %s", config["embeddings"]["model_name"])
    explanation_embeddings = encode_texts(config["embeddings"]["model_name"], explanation_texts, logger)
    logger.info("Encoding context-only baseline texts")
    context_embeddings = encode_texts(config["embeddings"]["model_name"], context_texts, logger)

    np.savez_compressed(
        config["paths"]["explanation_embeddings_npz"],
        embeddings=explanation_embeddings,
        activations=bundle.activations.astype(np.float32),
        layers=bundle.layers.astype(np.int64),
    )
    np.savez_compressed(
        config["paths"]["context_embeddings_npz"],
        embeddings=context_embeddings,
        activations=bundle.activations.astype(np.float32),
        layers=bundle.layers.astype(np.int64),
    )
    logger.info("Saved explanation embeddings to %s", config["paths"]["explanation_embeddings_npz"])
    logger.info("Saved context embeddings to %s", config["paths"]["context_embeddings_npz"])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
