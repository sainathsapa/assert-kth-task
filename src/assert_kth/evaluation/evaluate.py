from __future__ import annotations

import argparse
from pathlib import Path

from collections import Counter

import numpy as np
import torch

from assert_kth.evaluation.metrics import (
    cosine_alignment,
    fraction_of_variance_explained,
    grouped_metrics,
    mean_squared_error,
    neighbor_preservation,
)
from assert_kth.training.train_reconstructor import run_training
from assert_kth.utils.research import export_table_csv, flatten_metrics
from assert_kth.utils.runtime import get_logger, layer_name, load_activation_bundle, load_config, load_json, prepare_runtime_environment, save_json
from assert_kth.visualization.plots import (
    plot_activation_projection,
    plot_activation_projection_umap,
    plot_error_histogram,
    plot_explanation_diversity,
    plot_metric_by_layer,
    plot_metric_heatmap,
    plot_activation_projection_interactive,
    write_qualitative_cards,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def load_predictions(path: str) -> np.ndarray:
    """Load persisted reconstruction predictions from a stage output."""
    return np.load(path, allow_pickle=True)["predictions"].astype(np.float32)


def evaluate_run(name: str, original: np.ndarray, reconstructed: np.ndarray, layers: np.ndarray, neighbor_k: int) -> dict:
    """Evaluate one reconstruction method with scalar and grouped metrics."""
    # Compute both the global score and the layer-wise slices used in the report.
    max_layer = int(np.max(layers)) if len(layers) else 0
    layer_bands = np.array([layer_name(int(layer), max_layer) for layer in layers], dtype=object)
    return {
        "overall": {
            "fve": fraction_of_variance_explained(original, reconstructed),
            "cosine": cosine_alignment(original, reconstructed),
            "neighbor_preservation": neighbor_preservation(original, reconstructed, neighbor_k),
            "mse": mean_squared_error(original, reconstructed),
        },
        "by_layer": grouped_metrics(original, reconstructed, layers, neighbor_k),
        "by_layer_band": grouped_metrics(original, reconstructed, layer_bands, neighbor_k),
        "errors": np.mean((original - reconstructed) ** 2, axis=1).tolist(),
        "name": name,
    }


def build_qualitative_cards(
    bundle,
    explanations: list[dict],
    predictions: np.ndarray,
    count: int,
) -> list[dict]:
    """Select low-error qualitative examples for inspection cards."""
    # Start from the lowest-error examples so the cards show cases where the
    # natural-language bottleneck is at least partially working.
    errors = np.mean((bundle.activations - predictions) ** 2, axis=1)
    cosines = np.sum(
        (bundle.activations / (np.linalg.norm(bundle.activations, axis=1, keepdims=True) + 1e-12))
        * (predictions / (np.linalg.norm(predictions, axis=1, keepdims=True) + 1e-12)),
        axis=1,
    )
    order = np.argsort(errors)[:count]
    cards = []
    for idx in order.tolist():
        cards.append(
            {
                "token": bundle.tokens[idx],
                "layer": int(bundle.layers[idx]),
                "context": bundle.contexts[idx],
                "explanation": explanations[idx]["explanation"],
                "neighbors": explanations[idx]["neighbors"],
                "cosine": float(cosines[idx]),
                "mse": float(errors[idx]),
            }
        )
    return cards


def run(config: dict) -> None:
    """Evaluate all available reconstructions and write figures/tables."""
    prepare_runtime_environment(config)
    logger = get_logger("evaluate")
    bundle = load_activation_bundle(config["paths"]["sampled_npz"])
    explanations = load_json(config["paths"]["explanations_json"])
    figures_dir = config["paths"]["figures_dir"]
    logger.info("Loaded %d sampled activations and %d explanations", len(bundle.activations), len(explanations))

    runs = {}
    reconstructor_preds = load_predictions(str(Path(config["paths"]["reconstructor_dir"]) / "language_reconstructor_predictions.npz"))
    runs["language"] = evaluate_run(
        "language",
        bundle.activations,
        reconstructor_preds,
        bundle.layers,
        config["evaluation"]["neighbor_k"],
    )
    logger.info("Computed language bottleneck metrics")

    auto_path = Path(config["paths"]["autoencoder_dir"]) / "direct_autoencoder_predictions.npz"
    if auto_path.exists():
        runs["direct_autoencoder"] = evaluate_run(
            "direct_autoencoder",
            bundle.activations,
            load_predictions(str(auto_path)),
            bundle.layers,
            config["evaluation"]["neighbor_k"],
        )
        logger.info("Computed direct autoencoder baseline metrics")

    proj_path = Path(config["paths"]["random_projection_dir"]) / "random_projection_predictions.npz"
    if proj_path.exists():
        runs["random_projection"] = evaluate_run(
            "random_projection",
            bundle.activations,
            load_predictions(str(proj_path)),
            bundle.layers,
            config["evaluation"]["neighbor_k"],
        )
        logger.info("Computed random projection baseline metrics")

    # These two baselines are trained here so evaluation remains a single entrypoint
    # once explanation and context embeddings already exist on disk.
    context_payload = np.load(config["paths"]["context_embeddings_npz"], allow_pickle=True)
    context_outputs = run_training(
        context_payload["embeddings"].astype(np.float32),
        bundle.activations.astype(np.float32),
        config,
        config["paths"]["context_only_dir"],
        "context_only",
    )
    runs["context_only"] = evaluate_run(
        "context_only",
        bundle.activations,
        load_predictions(context_outputs["predictions"]),
        bundle.layers,
        config["evaluation"]["neighbor_k"],
    )
    logger.info("Computed context-only baseline metrics")

    explanation_payload = np.load(config["paths"]["explanation_embeddings_npz"], allow_pickle=True)
    shuffled = np.random.default_rng(config["seed"]).permutation(explanation_payload["embeddings"])
    # The shuffled explanation baseline keeps the same embedding distribution
    # while destroying the alignment between explanations and activations.
    random_outputs = run_training(
        shuffled.astype(np.float32),
        bundle.activations.astype(np.float32),
        config,
        config["paths"]["random_explanation_dir"],
        "random_explanation",
    )
    runs["random_explanation"] = evaluate_run(
        "random_explanation",
        bundle.activations,
        load_predictions(random_outputs["predictions"]),
        bundle.layers,
        config["evaluation"]["neighbor_k"],
    )
    logger.info("Computed random explanation baseline metrics")

    save_json(config["paths"]["eval_json"], runs)
    logger.info("Saved evaluation summary to %s", config["paths"]["eval_json"])
    if "tables_dir" in config.get("paths", {}):
        export_table_csv(Path(config["paths"]["tables_dir"]) / "overall_metrics.csv", flatten_metrics(runs))
        layer_rows = [
            {"method": method, "layer": layer, **metrics}
            for method, payload in runs.items()
            for layer, metrics in payload.get("by_layer", {}).items()
        ]
        export_table_csv(Path(config["paths"]["tables_dir"]) / "layer_metrics.csv", layer_rows)
        logger.info("Saved evaluation tables to %s", config["paths"]["tables_dir"])

    layer_metrics = runs["language"]["by_layer"]
    plot_metric_by_layer("fve", layer_metrics, figures_dir)
    plot_metric_by_layer("neighbor_preservation", layer_metrics, figures_dir)
    plot_error_histogram(np.array(runs["language"]["errors"]), figures_dir)
    plot_activation_projection(bundle.activations, reconstructor_preds, figures_dir)
    plot_activation_projection_umap(bundle.activations, reconstructor_preds, figures_dir)
    plot_metric_heatmap(runs, figures_dir)
    plot_activation_projection_interactive(bundle.activations, reconstructor_preds, bundle.layers, bundle.tokens, figures_dir)
    cards = build_qualitative_cards(bundle, explanations, reconstructor_preds, config["evaluation"]["qualitative_examples"])
    write_qualitative_cards(cards, figures_dir)

    # Explanation diversity diagnostics
    explanation_texts = [row["explanation"] for row in explanations]
    explanation_counts = Counter(explanation_texts)
    exp_payload = np.load(config["paths"]["explanation_embeddings_npz"], allow_pickle=True)
    plot_explanation_diversity(explanation_counts, exp_payload["embeddings"], figures_dir)
    explanation_diversity_metrics = {
        "num_unique_explanations": len(explanation_counts),
        "num_total_explanations": len(explanation_texts),
        "unique_fraction": len(explanation_counts) / max(1, len(explanation_texts)),
        "top_explanation_fraction": max(explanation_counts.values()) / max(1, len(explanation_texts)),
    }
    save_json(Path(config["paths"]["metrics_dir"]) / "explanation_diversity.json", explanation_diversity_metrics)
    logger.info("Explanation diversity: %d unique / %d total = %.3f",
                explanation_diversity_metrics["num_unique_explanations"],
                explanation_diversity_metrics["num_total_explanations"],
                explanation_diversity_metrics["unique_fraction"])

    # Cross-layer transfer evaluation (train on layer L, evaluate on neighboring layers)
    unique_layers = sorted(set(int(l) for l in bundle.layers))
    cross_layer_results = {}
    if len(unique_layers) >= 3:
        for center_layer in unique_layers[1:-1]:  # Skip first and last
            train_mask = bundle.layers == center_layer
            if np.sum(train_mask) < config["training"]["batch_size"]:
                continue
            train_features = exp_payload["embeddings"][train_mask].astype(np.float32)
            train_targets = bundle.activations[train_mask].astype(np.float32)
            cross_outputs = run_training(
                train_features, train_targets, config,
                config["paths"]["reconstructor_dir"],
                f"cross_layer_{center_layer}",
            )
            cross_preds = np.load(cross_outputs["predictions"], allow_pickle=True)["predictions"].astype(np.float32)
            # Evaluate on neighboring layers
            for delta in [-1, 1]:
                neighbor_layer = center_layer + delta
                if neighbor_layer not in unique_layers:
                    continue
                eval_mask = bundle.layers == neighbor_layer
                if np.sum(eval_mask) < config["evaluation"]["neighbor_k"] + 1:
                    continue
                
                # Cross-layer preds were trained and predicted ONLY on the center layer slice
                # but we are trying to index them with a mask that belongs to the full bundle.
                # Since the model only saw 'center_layer' activations, it can only predict
                # for that dimension. Cross-layer evaluation requires running the model
                # on the neighbor layer's embeddings.
                
                # Load the checkpoint trained on the center layer
                checkpoint = torch.load(cross_outputs["checkpoint"], map_location="cpu")
                from assert_kth.training.train_reconstructor import Reconstructor
                model = Reconstructor(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["output_dim"])
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                
                neighbor_features = exp_payload["embeddings"][eval_mask].astype(np.float32)
                with torch.no_grad():
                    neighbor_preds = model(torch.from_numpy(neighbor_features)).numpy().astype(np.float32)

                result = evaluate_run(
                    f"cross_{center_layer}_to_{neighbor_layer}",
                    bundle.activations[eval_mask],
                    neighbor_preds,
                    bundle.layers[eval_mask],
                    config["evaluation"]["neighbor_k"],
                )
                cross_layer_results[f"layer_{center_layer}_to_{neighbor_layer}"] = result["overall"]
        if cross_layer_results:
            save_json(Path(config["paths"]["metrics_dir"]) / "cross_layer_transfer.json", cross_layer_results)
            export_table_csv(
                Path(config["paths"]["tables_dir"]) / "cross_layer_transfer.csv",
                [{"transfer": k, **v} for k, v in cross_layer_results.items()],
            )
            logger.info("Cross-layer transfer evaluation complete: %d transfers", len(cross_layer_results))

    logger.info("Saved figures and qualitative cards to %s", figures_dir)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
