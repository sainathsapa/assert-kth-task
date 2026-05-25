from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from assert_kth.training.train_reconstructor import run_training
from assert_kth.utils.runtime import ensure_dir, get_logger, load_activation_bundle, load_config, prepare_runtime_environment, save_torch_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def run(config: dict) -> None:
    """Train a random numeric bottleneck baseline with a fixed projection."""
    prepare_runtime_environment(config)
    set_seed(config["seed"])
    logger = get_logger("train:random_projection")
    bundle = load_activation_bundle(config["paths"]["sampled_npz"])
    logger.info("Loaded sampled activations from %s", config["paths"]["sampled_npz"])
    input_dim = bundle.activations.shape[1]
    proj_dim = min(config["random_projection"]["projection_dim"], input_dim)
    # Use a fixed random matrix so the baseline is reproducible and easy to compare.
    projection = np.random.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(input_dim, proj_dim)).astype(np.float32)
    projected = bundle.activations @ projection
    logger.info("Projected activations from dim=%d to dim=%d", input_dim, proj_dim)

    ensure_dir(config["paths"]["random_projection_dir"])
    save_torch_checkpoint(
        str(Path(config["paths"]["random_projection_dir"]) / "projection.pt"),
        {"projection": projection},
    )
    run_training(
        projected.astype(np.float32),
        bundle.activations.astype(np.float32),
        config,
        config["paths"]["random_projection_dir"],
        "random_projection",
    )
    logger.info("Training complete")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
