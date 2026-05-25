from __future__ import annotations

import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml


@dataclass
class ActivationBundle:
    activations: np.ndarray
    layers: np.ndarray
    token_ids: np.ndarray
    positions: np.ndarray
    texts: list[str]
    tokens: list[str]
    contexts: list[str]


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class ColorFormatter(logging.Formatter):
    COLORS = {
        "INFO": "\033[36m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "\033[37m")
        base = super().format(record)
        return f"{color}{base}{self.RESET}"


class PlainFormatter(logging.Formatter):
    """File logs should be grep-friendly and free of terminal escape codes."""


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(ColorFormatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s"))
    logger.addHandler(stream_handler)

    log_dir = Path(os.environ.get("ASSERT_KTH_LOG_DIR", "outputs/logs"))
    try:
        ensure_dir(log_dir)
        file_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
        file_handler.setFormatter(PlainFormatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s"))
        logger.addHandler(file_handler)
    except OSError:
        # Logging must never block experiment execution; the stream handler still
        # exposes progress if the filesystem is unexpectedly read-only.
        pass
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def notebook_status(message: str, level: str = "info") -> None:
    """Render a compact colored status line in notebooks and terminals."""
    colors = {
        "info": "\033[36m",
        "success": "\033[32m",
        "warning": "\033[33m",
        "error": "\033[31m",
    }
    prefix = {
        "info": "INFO",
        "success": "OK",
        "warning": "WARN",
        "error": "ERROR",
    }.get(level, "INFO")
    color = colors.get(level, colors["info"])
    print(f"{color}[{prefix}] {message}\033[0m", file=sys.stdout)


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(path: str | os.PathLike[str], payload: Any) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def load_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def set_seed(seed: int) -> None:
    """Seed all numerical backends used by the experiment.

    The pipeline studies small effects in activation geometry, so uncontrolled
    stochasticity can make a weak language-bottleneck signal look stronger or
    weaker than it is. We therefore centralize seeding rather than relying on
    notebook-global state.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def resolve_device(name: str) -> str:
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def prepare_runtime_environment(config: dict[str, Any]) -> None:
    paths = config.get("paths", {})
    directory_keys = [
        "data_dir",
        "raw_data_dir",
        "processed_data_dir",
        "metadata_dir",
        "hf_home",
        "hf_datasets_cache",
        "hf_models_cache",
        "matplotlib_cache",
        "downloaded_models_dir",
        "tokenizer_dir",
        "checkpoints_dir",
        "reconstructor_dir",
        "autoencoder_dir",
        "random_projection_dir",
        "context_only_dir",
        "random_explanation_dir",
        "figures_dir",
        "tables_dir",
        "reports_dir",
        "logs_dir",
        "metrics_dir",
        "manifests_dir",
        "comparisons_dir",
        "interactive_graphs_dir",
        "graph_interpretations_dir",
    ]
    for key in directory_keys:
        if key in paths:
            ensure_dir(paths[key])

    if "hf_home" in paths:
        os.environ["HF_HOME"] = str(Path(paths["hf_home"]).resolve())
    if "hf_datasets_cache" in paths:
        os.environ["HF_DATASETS_CACHE"] = str(Path(paths["hf_datasets_cache"]).resolve())
    if "hf_models_cache" in paths:
        resolved = str(Path(paths["hf_models_cache"]).resolve())
        os.environ["TRANSFORMERS_CACHE"] = resolved
        os.environ["HUGGINGFACE_HUB_CACHE"] = resolved
    if "downloaded_models_dir" in paths:
        # Sentence-transformers uses its own cache variable in some versions.
        # Keeping it local avoids silent dependence on a user's global cache.
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str((Path(paths["downloaded_models_dir"]) / "sentence_transformers").resolve())
    if "matplotlib_cache" in paths:
        os.environ["MPLCONFIGDIR"] = str(Path(paths["matplotlib_cache"]).resolve())
    if "logs_dir" in paths:
        os.environ["ASSERT_KTH_LOG_DIR"] = str(Path(paths["logs_dir"]).resolve())
    if not os.environ.get("LOKY_MAX_CPU_COUNT"):
        os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)


def clean_token(token: str) -> str:
    """Remove BPE artifacts like 'Ġ' or ' ' and return a clean string for human reading."""
    if not isinstance(token, str):
        return str(token)
    # Ġ -> Space (Byte-level BPE like GPT-2/RoBERTa/SmolLM)
    #   -> Space (SentencePiece)
    # <0x0A> -> Newline
    return token.replace("Ġ", " ").replace(" ", " ").replace("<0x0A>", "\n").strip()


def clean_tokens(tokens: list[str]) -> list[str]:
    """Apply cleanup to a list of tokens while preserving order."""
    return [clean_token(t) for t in tokens]


def context_window(tokens: list[str], idx: int, radius: int) -> str:
    """Return a bounded local token context for qualitative interpretation."""
    start = max(0, idx - radius)
    end = min(len(tokens), idx + radius + 1)
    pieces = tokens[start:end]
    return "".join(pieces).strip()


def normalize_rows(array: np.ndarray) -> np.ndarray:
    """Normalize activation rows while avoiding division blow-ups near zero."""
    norms = np.linalg.norm(array, axis=1, keepdims=True) + 1e-12
    return array / norms


def batched(items: Iterable[Any], batch_size: int) -> Iterable[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def save_activation_bundle(path: str | os.PathLike[str], bundle: ActivationBundle) -> None:
    ensure_dir(Path(path).parent)
    np.savez_compressed(
        path,
        activations=bundle.activations.astype(np.float32),
        layers=bundle.layers.astype(np.int64),
        token_ids=bundle.token_ids.astype(np.int64),
        positions=bundle.positions.astype(np.int64),
        texts=np.array(bundle.texts, dtype=object),
        tokens=np.array(bundle.tokens, dtype=object),
        contexts=np.array(bundle.contexts, dtype=object),
    )


def load_activation_bundle(path: str | os.PathLike[str]) -> ActivationBundle:
    payload = np.load(path, allow_pickle=True)
    return ActivationBundle(
        activations=payload["activations"],
        layers=payload["layers"],
        token_ids=payload["token_ids"],
        positions=payload["positions"],
        texts=payload["texts"].tolist(),
        tokens=payload["tokens"].tolist(),
        contexts=payload["contexts"].tolist(),
    )


def train_val_split(num_items: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(num_items)
    rng.shuffle(indices)
    val_size = max(1, int(num_items * val_fraction))
    return indices[val_size:], indices[:val_size]


def save_torch_checkpoint(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    torch.save(payload, path)


def load_torch_checkpoint(path: str | os.PathLike[str], map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location)


def layer_name(layer_id: int, max_layer: int) -> str:
    if layer_id <= max_layer // 3:
        return "early"
    if layer_id <= (2 * max_layer) // 3:
        return "middle"
    return "late"
