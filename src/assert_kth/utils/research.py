from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from assert_kth.utils.runtime import ensure_dir, save_json, clean_token


def make_experiment_id(prefix: str = "assert-kth") -> str:
    """Create a stable, timestamped identifier for one reproducibility unit."""
    timestamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    return f"{prefix}-{timestamp}"


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect hardware metadata without requiring non-standard system packages."""
    metadata: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        metadata["cuda_device_count"] = torch.cuda.device_count()
        metadata["cuda_device_name"] = torch.cuda.get_device_name(0)
        metadata["cuda_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return metadata


def directory_fingerprint(path: str | os.PathLike[str], max_files: int = 128) -> dict[str, Any]:
    """Summarize a local artifact directory for reproducibility manifests.

    The function intentionally hashes file metadata rather than full model
    weights. Full cryptographic checksums of multi-GB model directories are too
    expensive for routine notebook execution, but metadata fingerprints still
    expose whether the expected local cache exists and is stable.
    """
    root = Path(path)
    if not root.exists():
        return {"path": str(root), "exists": False, "file_count": 0, "total_bytes": 0, "metadata_sha256": None}

    files = sorted([item for item in root.rglob("*") if item.is_file()])
    digest = hashlib.sha256()
    total_bytes = 0
    for item in files[:max_files]:
        stat = item.stat()
        total_bytes += stat.st_size
        digest.update(str(item.relative_to(root)).encode("utf-8"))
        digest.update(str(stat.st_size).encode("utf-8"))
    if len(files) > max_files:
        total_bytes = sum(item.stat().st_size for item in files)
    return {
        "path": str(root),
        "exists": True,
        "file_count": len(files),
        "total_bytes": int(total_bytes),
        "metadata_sha256": digest.hexdigest(),
        "fingerprinted_files": min(len(files), max_files),
    }


def count_torch_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Count model parameters for memory and scaling discussion."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def estimate_parameter_memory_bytes(parameter_count: int, dtype: torch.dtype) -> int:
    """Estimate parameter memory from dtype; activations and optimizer state are excluded."""
    bytes_per_value = {
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float32: 4,
        torch.float64: 8,
    }.get(dtype, 4)
    return int(parameter_count * bytes_per_value)


def token_statistics(tokens: list[str], layers: np.ndarray | None = None) -> dict[str, Any]:
    """Summarize token distribution and layer coverage for activation datasets."""
    # Clean tokens from BPE artifacts before counting
    cleaned = [clean_token(token) for token in tokens]
    non_empty = [t for t in cleaned if t]
    counts = Counter(non_empty)
    payload: dict[str, Any] = {
        "num_tokens": len(tokens),
        "num_non_empty_tokens": len(non_empty),
        "unique_tokens": len(counts),
        "top_tokens": counts.most_common(20),
    }
    if layers is not None and len(layers):
        layer_counts = Counter(int(layer) for layer in layers.tolist())
        payload["layer_counts"] = dict(sorted(layer_counts.items()))
    return payload


def benchmark_callable(name: str, fn, repetitions: int = 5) -> dict[str, Any]:
    """Measure latency of a callable while preserving deterministic execution."""
    durations: list[float] = []
    for _ in range(repetitions):
        started = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - started)
    values = np.array(durations, dtype=np.float64)
    return {
        "name": name,
        "repetitions": repetitions,
        "mean_seconds": float(values.mean()),
        "median_seconds": float(np.median(values)),
        "p95_seconds": float(np.quantile(values, 0.95)),
        "min_seconds": float(values.min()),
        "max_seconds": float(values.max()),
    }


def export_table_csv(path: str | os.PathLike[str], rows: list[dict[str, Any]]) -> None:
    """Persist analysis tables in a reviewer-friendly CSV format."""
    ensure_dir(Path(path).parent)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_experiment_manifest(
    output_path: str | os.PathLike[str],
    *,
    experiment_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the central manifest used by external artifact reviewers."""
    manifest = {
        "experiment_id": experiment_id,
        "created_at_unix": time.time(),
        "config": config,
        "hardware": collect_hardware_metadata(),
        "metrics": metrics or {},
        "artifacts": {
            key: directory_fingerprint(path)
            for key, path in {
                "data_raw": config["paths"].get("raw_data_dir"),
                "data_processed": config["paths"].get("processed_data_dir"),
                "models_downloaded": config["paths"].get("downloaded_models_dir"),
                "models_checkpoints": config["paths"].get("checkpoints_dir"),
                "outputs": "outputs",
            }.items()
            if path
        },
        "extra": extra or {},
    }
    save_json(output_path, manifest)
    return manifest


def flatten_metrics(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten nested evaluation JSON into a table suitable for CSV export."""
    rows: list[dict[str, Any]] = []
    for method, payload in evaluation.items():
        row = {"method": method}
        row.update(payload.get("overall", {}))
        rows.append(row)
    return rows


def prompt_perturbations(context: str) -> dict[str, str]:
    """Construct deterministic lexical perturbations for prompt-sensitivity analysis."""
    return {
        "original": context,
        "lowercase": context.lower(),
        "truncated_half": context[: max(1, len(context) // 2)],
        "punctuation_removed": "".join(ch for ch in context if ch.isalnum() or ch.isspace()),
        "whitespace_collapsed": " ".join(context.split()),
    }
