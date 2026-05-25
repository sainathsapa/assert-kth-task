from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from assert_kth.utils.runtime import (
    ActivationBundle,
    clean_tokens,
    context_window,
    get_logger,
    load_config,
    prepare_runtime_environment,
    resolve_device,
    resolve_dtype,
    save_activation_bundle,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def run(config: dict) -> None:
    """Extract token-level post-block hidden states for the configured corpus."""
    prepare_runtime_environment(config)
    set_seed(config["seed"])
    logger = get_logger("extract")
    device = resolve_device(config["model"]["device"])
    if device != config["model"]["device"]:
        logger.warning("Requested device=%s but falling back to %s", config["model"]["device"], device)
    logger.info("Dataset cache directory: %s", config["paths"].get("hf_datasets_cache"))
    logger.info("Model cache directory: %s", config["paths"].get("hf_models_cache"))
    logger.info("Loading dataset %s", config["data"]["dataset_name"])

    # The dataset cache is repository-local. This makes the download boundary
    # visible during artifact review and prevents accidental dependence on a
    # pre-existing global Hugging Face cache.
    dataset_args = [config["data"]["dataset_name"]]
    if config["data"].get("dataset_config"):
        dataset_args.append(config["data"]["dataset_config"])
    dataset = load_dataset(
        *dataset_args,
        split=config["data"]["split"],
        cache_dir=config["paths"].get("hf_datasets_cache"),
    )
    text_field = config["data"]["text_field"]
    texts = [
        row[text_field]
        for row in dataset.select(range(min(len(dataset), config["data"]["max_texts"])))
        if row.get(text_field)
    ]
    logger.info("Selected %d texts using field '%s'", len(texts), text_field)

    logger.info("Dataset materialized with %d rows in split '%s'", len(dataset), config["data"]["split"])
    logger.info("Loading tokenizer and model %s", config["model"]["name"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"],
        cache_dir=config["paths"].get("hf_models_cache"),
        local_files_only=config["model"].get("local_files_only", False),
        revision=config["model"].get("revision", "main"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Tokenizer had no pad token; using EOS token for deterministic batching")
    tokenizer_snapshot_dir = Path(config["paths"]["tokenizer_dir"]) / config["model"]["name"].replace("/", "__")
    tokenizer.save_pretrained(tokenizer_snapshot_dir)
    logger.info("Saved tokenizer snapshot to %s", tokenizer_snapshot_dir)
    logger.info("Loading model weights into local cache if missing")
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["name"],
        cache_dir=config["paths"].get("hf_models_cache"),
        local_files_only=config["model"].get("local_files_only", False),
        revision=config["model"].get("revision", "main"),
        torch_dtype=resolve_dtype(config["model"]["dtype"]),
    )
    model.to(device)
    model.eval()
    logger.info("Model ready on device=%s dtype=%s", device, config["model"]["dtype"])

    activations = []
    layers = []
    token_ids = []
    positions = []
    source_texts: list[str] = []
    tokens_out: list[str] = []
    contexts: list[str] = []
    context_radius = config["data"]["context_window"]

    with torch.no_grad():
        for text in tqdm(texts, desc="extract"):
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=config["data"]["max_tokens_per_text"],
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states[1:]
            ids = inputs["input_ids"][0].detach().cpu().numpy()
            # Clean tokens to remove BPE artifacts for human reading
            token_pieces = clean_tokens(tokenizer.convert_ids_to_tokens(ids.tolist()))

            # We treat each post-block residual state as a token-level feature source.
            for layer_idx, hidden in enumerate(hidden_states):
                layer_array = hidden[0].detach().cpu().numpy()
                for pos, vector in enumerate(layer_array):
                    activations.append(vector.astype(np.float32))
                    layers.append(layer_idx)
                    token_ids.append(int(ids[pos]))
                    positions.append(pos)
                    source_texts.append(text)
                    tokens_out.append(token_pieces[pos])
                    contexts.append(context_window(token_pieces, pos, context_radius))
    logger.info(
        "Collected %d activation vectors across %d layers",
        len(activations),
        len(set(layers)),
    )

    bundle = ActivationBundle(
        activations=np.stack(activations),
        layers=np.array(layers),
        token_ids=np.array(token_ids),
        positions=np.array(positions),
        texts=source_texts,
        tokens=tokens_out,
        contexts=contexts,
    )
    save_activation_bundle(config["paths"]["activations_npz"], bundle)
    logger.info("Saved activations to %s", config["paths"]["activations_npz"])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
