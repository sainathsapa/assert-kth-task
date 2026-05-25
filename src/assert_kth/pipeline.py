from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from assert_kth.data.extract_activations import run as extract_activations
from assert_kth.data.sample_activations import run as sample_activations
from assert_kth.evaluation.evaluate import run as evaluate
from assert_kth.features.embed_explanations import run as embed_explanations
from assert_kth.features.verbalize_activations import run as verbalize_activations
from assert_kth.training.train_autoencoder_baseline import run as train_autoencoder_baseline
from assert_kth.training.train_random_projection_baseline import run as train_random_projection_baseline
from assert_kth.training.train_reconstructor import run as train_language_reconstructor
from assert_kth.utils.research import flatten_metrics, make_experiment_id, write_experiment_manifest
from assert_kth.utils.runtime import get_logger
from assert_kth.utils.runtime import load_json


@dataclass(frozen=True)
class PipelineStage:
    """Named execution unit for the canonical experiment pipeline."""

    name: str
    description: str
    function: Callable[[dict[str, Any]], None]


CANONICAL_STAGES: tuple[PipelineStage, ...] = (
    PipelineStage("extract_activations", "Load dataset/model and save token-level hidden states.", extract_activations),
    PipelineStage("sample_activations", "Construct a layer-balanced activation subset.", sample_activations),
    PipelineStage("verbalize_activations", "Generate one explanation per sampled activation.", verbalize_activations),
    PipelineStage("embed_explanations", "Encode explanations and raw-context baseline text.", embed_explanations),
    PipelineStage("train_language_reconstructor", "Train the natural-language bottleneck decoder.", train_language_reconstructor),
    PipelineStage("train_autoencoder_baseline", "Train the direct activation autoencoder baseline.", train_autoencoder_baseline),
    PipelineStage("train_random_projection_baseline", "Train the random numeric bottleneck baseline.", train_random_projection_baseline),
    PipelineStage("evaluate", "Evaluate all methods and write plots/tables.", evaluate),
)


def list_pipeline_callables() -> list[str]:
    """Return the ordered callable stage names executed by the canonical pipeline."""
    return [stage.name for stage in CANONICAL_STAGES]


def run_pipeline(config: dict[str, Any], stages: tuple[PipelineStage, ...] = CANONICAL_STAGES) -> list[str]:
    """Execute all configured pipeline stages sequentially with visible logging."""
    logger = get_logger("pipeline")
    experiment_id = make_experiment_id(config.get("experiments", {}).get("project_name", "assert-kth"))
    executed: list[str] = []
    for stage in stages:
        # Each stage is logged separately so artifact review can trace exactly
        # where a pipeline run succeeded or stopped.
        logger.info("Starting stage: %s - %s", stage.name, stage.description)
        stage.function(config)
        executed.append(stage.name)
        logger.info("Completed stage: %s", stage.name)
    metrics = {}
    try:
        metrics = load_json(config["paths"]["eval_json"])
    except FileNotFoundError:
        logger.warning("Evaluation metrics were not available when writing the run manifest")
    manifest_path = f"{config['paths']['manifests_dir']}/{experiment_id}.json"
    # Persist the final run manifest alongside the metrics so the artifact is
    # self-contained when it is reviewed or shared.
    write_experiment_manifest(
        manifest_path,
        experiment_id=experiment_id,
        config=config,
        metrics={"overall": flatten_metrics(metrics)} if metrics else {},
        extra={"executed_stages": executed},
    )
    logger.info("Saved experiment manifest to %s", manifest_path)
    return executed
