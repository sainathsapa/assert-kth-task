from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from assert_kth.utils.runtime import ensure_dir, get_logger, load_config, prepare_runtime_environment, save_torch_checkpoint, set_seed, train_val_split


class Reconstructor(nn.Module):
    """Small MLP decoder from bottleneck features back to activation space."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def run_training(features: np.ndarray, targets: np.ndarray, config: dict, output_dir: str, name: str) -> dict:
    """Train a deterministic MLP reconstructor and persist predictions."""
    set_seed(config["seed"])
    logger = get_logger(f"train:{name}")
    train_idx, val_idx = train_val_split(len(features), config["training"]["val_fraction"], config["seed"])
    logger.info(
        "Starting training with features=%s targets=%s train=%d val=%d",
        tuple(features.shape),
        tuple(targets.shape),
        len(train_idx),
        len(val_idx),
    )

    # The reconstructor is intentionally small: the experiment tests whether the
    # language bottleneck preserves information, not whether a large decoder can
    # compensate for a weak bottleneck. This architectural constraint makes the
    # negative result interpretable rather than merely under-optimized.
    model = Reconstructor(features.shape[1], config["training"]["hidden_dim"], targets.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(features[train_idx]), torch.from_numpy(targets[train_idx])),
        batch_size=config["training"]["batch_size"],
        shuffle=True,
    )
    val_features = torch.from_numpy(features[val_idx])
    val_targets = torch.from_numpy(targets[val_idx])

    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(config["training"]["epochs"]):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_features), val_targets).item()
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_loss": float(val_loss)})
        if (epoch + 1) == 1 or (epoch + 1) == config["training"]["epochs"] or (epoch + 1) % 5 == 0:
            logger.info(
                "Epoch %d/%d train_loss=%.6f val_loss=%.6f",
                epoch + 1,
                config["training"]["epochs"],
                float(np.mean(train_losses)),
                float(val_loss),
            )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    with torch.no_grad():
        predictions = model(torch.from_numpy(features)).cpu().numpy().astype(np.float32)

    ensure_dir(output_dir)
    checkpoint_path = str(Path(output_dir) / f"{name}.pt")
    save_torch_checkpoint(
        checkpoint_path,
        {
            "state_dict": best_state,
            "input_dim": features.shape[1],
            "hidden_dim": config["training"]["hidden_dim"],
            "output_dim": targets.shape[1],
            "history": history,
        },
    )
    predictions_path = str(Path(output_dir) / f"{name}_predictions.npz")
    np.savez_compressed(predictions_path, predictions=predictions, targets=targets.astype(np.float32))
    logger.info("Saved checkpoint to %s", checkpoint_path)
    logger.info("Saved predictions to %s", predictions_path)
    return {"checkpoint": checkpoint_path, "predictions": predictions_path, "history": history}


def run(config: dict) -> None:
    """Train the main language-bottleneck activation reconstructor."""
    prepare_runtime_environment(config)
    payload = np.load(config["paths"]["explanation_embeddings_npz"], allow_pickle=True)
    logger = get_logger("train:language")
    logger.info("Loaded explanation embeddings from %s", config["paths"]["explanation_embeddings_npz"])
    run_training(
        payload["embeddings"].astype(np.float32),
        payload["activations"].astype(np.float32),
        config,
        config["paths"]["reconstructor_dir"],
        "language_reconstructor",
    )
    logger.info("Training complete")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
