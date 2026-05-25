from __future__ import annotations

import argparse
import os

import numpy as np

if not os.environ.get("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

from assert_kth.utils.runtime import (
    ActivationBundle,
    get_logger,
    load_activation_bundle,
    load_config,
    normalize_rows,
    prepare_runtime_environment,
    save_activation_bundle,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def select_diverse_indices(vectors: np.ndarray, num_samples: int, clustering_k: int, seed: int) -> np.ndarray:
    """Select a deterministic, diverse subset from one activation layer."""
    if len(vectors) <= num_samples:
        return np.arange(len(vectors))
    _ = clustering_k  # Kept for config compatibility with earlier artifact runs.
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(vectors)))
    picks = [first]
    min_distances = np.linalg.norm(vectors - vectors[first], axis=1)
    while len(picks) < num_samples:
        min_distances[picks] = -np.inf
        next_idx = int(np.argmax(min_distances))
        picks.append(next_idx)
        next_distances = np.linalg.norm(vectors - vectors[next_idx], axis=1)
        min_distances = np.minimum(min_distances, next_distances)
    return np.array(picks, dtype=int)


def filter_duplicate_contexts(bundle: ActivationBundle) -> np.ndarray:
    """Return indices after removing repeated layer-token-context triples."""
    seen = set()
    keep = []
    for idx, key in enumerate(zip(bundle.layers.tolist(), bundle.token_ids.tolist(), bundle.contexts)):
        if key in seen:
            continue
        seen.add(key)
        keep.append(idx)
    return np.array(keep, dtype=int)


def run(config: dict) -> None:
    """Build the layer-balanced activation subset used for verbalization."""
    prepare_runtime_environment(config)
    set_seed(config["seed"])
    logger = get_logger("sample")

    bundle = load_activation_bundle(config["paths"]["activations_npz"])
    logger.info("Loaded %d activations from %s", len(bundle.activations), config["paths"]["activations_npz"])
    keep = np.arange(len(bundle.activations))
    if config["sampling"]["deduplicate_by_context"]:
        keep = filter_duplicate_contexts(bundle)
        logger.info("Deduplicated activation pool from %d to %d", len(bundle.activations), len(keep))

    activations = bundle.activations[keep]
    layers = bundle.layers[keep]

    chosen = []
    for layer in sorted(set(layers.tolist())):
        # Sampling per layer makes later ablations less confounded by layer size.
        layer_indices = np.where(layers == layer)[0]
        sampled_local = select_diverse_indices(
            normalize_rows(activations[layer_indices]),
            config["sampling"]["per_layer"],
            config["sampling"]["clustering_k"],
            config["seed"] + int(layer),
        )
        chosen.extend(layer_indices[sampled_local].tolist())
        logger.info("Layer %d: sampled %d examples from %d candidates", int(layer), len(sampled_local), len(layer_indices))

    chosen = np.array(sorted(set(chosen)), dtype=int)
    sampled = ActivationBundle(
        activations=activations[chosen],
        layers=bundle.layers[keep][chosen],
        token_ids=bundle.token_ids[keep][chosen],
        positions=bundle.positions[keep][chosen],
        texts=[bundle.texts[keep_idx] for keep_idx in keep[chosen]],
        tokens=[bundle.tokens[keep_idx] for keep_idx in keep[chosen]],
        contexts=[bundle.contexts[keep_idx] for keep_idx in keep[chosen]],
    )
    save_activation_bundle(config["paths"]["sampled_npz"], sampled)
    logger.info("Saved %d sampled activations to %s", len(sampled.activations), config["paths"]["sampled_npz"])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
