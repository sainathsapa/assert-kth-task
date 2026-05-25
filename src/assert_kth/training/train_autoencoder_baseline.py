from __future__ import annotations

import argparse

from assert_kth.training.train_reconstructor import run_training
from assert_kth.utils.runtime import get_logger, load_activation_bundle, load_config, prepare_runtime_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def run(config: dict) -> None:
    """Train the direct activation autoencoder baseline."""
    prepare_runtime_environment(config)
    logger = get_logger("train:autoencoder")
    bundle = load_activation_bundle(config["paths"]["sampled_npz"])
    logger.info("Loaded sampled activations from %s", config["paths"]["sampled_npz"])
    # This baseline is the direct numeric upper bound for the same decoder.
    run_training(
        bundle.activations.astype("float32"),
        bundle.activations.astype("float32"),
        config,
        config["paths"]["autoencoder_dir"],
        "direct_autoencoder",
    )
    logger.info("Training complete")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
