from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from assert_kth.utils.runtime import (
    get_logger,
    load_activation_bundle,
    load_config,
    prepare_runtime_environment,
    resolve_device,
    resolve_dtype,
    save_json,
)


FEW_SHOT_EXAMPLES = [
    (
        "The token represents a specific numeric value or quantity that defines the factual accuracy of the assertion.",
        "encoding precise quantitative data and numerical magnitude within a factual proposition",
    ),
    (
        "The token functions as a logical pivot, signaling a shift in perspective or a contradiction between independent clauses.",
        "detecting adversarial discourse relations and tracking semantic contrast in complex sentences",
    ),
    (
        "The token is a sub-component of a multi-token proper noun, essential for linking the current span to a previously established entity.",
        "maintaining cross-token referential coherence and entity identity within the hidden state",
    ),
    (
        "The token conveys the speaker's lack of commitment to the truth value of the statement, such as 'maybe' or 'perhaps'.",
        "tracking epistemic modality and quantifying the level of semantic uncertainty or hedging",
    ),
    (
        "The token occurs at a high-probability syntactic boundary, resolving the expected structure of a common phrase or idiom.",
        "encoding structural predictability and resolving local syntactic closure during sequence generation",
    ),
    (
        "The token identifies a specific temporal reference, anchoring the events described in the text to a relative or absolute timeline.",
        "tracking temporal grounding and maintaining chronological consistency across the discourse window",
    ),
    (
        "The token continues a complex scientific or technical term, ensuring domain-specific semantic continuity across multiple tokens.",
        "preserving technical terminology and domain-specific semantic integrity in specialized contexts",
    ),
    (
        "The token marks a causal relationship, indicating that the following clause provides a reason or consequence for the preceding one.",
        "tracking causal dependencies and logical flow between propositional units in the discourse",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def nearest_neighbor_indices(vectors: np.ndarray, k: int) -> np.ndarray:
    """Compute activation-neighborhood indices used to ground verbalization."""
    # Neighborhood prompting is central to the reproduction: explanations are
    # grounded in local activation geometry instead of only the token's text span.
    sims = cosine_similarity(vectors, vectors)
    np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1)[:, :k]


def build_prompt(token: str, context: str, neighbor_examples: list[str]) -> str:
    """Construct the neighborhood-grounded prompt for generator backends."""
    examples = "\n".join([f"Example meaning: {x} -> {y}" for x, y in FEW_SHOT_EXAMPLES])
    neighbors = "\n".join([f"- {item}" for item in neighbor_examples])
    return (
        f"{examples}\n"
        f"Target token: {token}\n"
        f"Target context: {context}\n"
        f"Nearest activation examples:\n{neighbors}\n"
        "Write one concise sentence describing what semantic information this activation likely represents."
    )


def heuristic_explanation(token: str, context: str, neighbor_contexts: list[str]) -> str:
    """Produce a deterministic explanation when no generator backend is configured."""
    # The heuristic backend is intentionally simple. It is a fallback that keeps
    # the pipeline runnable without requiring a second generative model.
    lower_context = context.lower()
    if any(char.isdigit() for char in token + context):
        topic = "tracking numeric content or arithmetic-related certainty"
    elif token.strip() in {".", ",", ";", ":", "!", "?"}:
        topic = "organizing punctuation, clause boundaries, or discourse rhythm"
    elif token[:1].isupper():
        topic = "maintaining entity identity or salient referential information"
    elif any(word in lower_context for word in ["but", "however", "although", "yet"]):
        topic = "tracking discourse contrast across nearby clauses"
    else:
        topic = "maintaining local semantic content implied by the surrounding phrase"
    if neighbor_contexts:
        return f"The model is likely {topic}, grounded by nearby contexts with similar local meaning."
    return f"The model is likely {topic}."


def extract_generated_explanation(generated_text: str, prompt: str) -> str:
    """Extract a single clean explanation sentence from model output."""
    # Generator outputs usually prefix the original prompt; remove it when present.
    text = generated_text[len(prompt) :] if generated_text.startswith(prompt) else generated_text
    return text.strip().split("\n")[0]


def run(config: dict) -> None:
    """Generate one natural-language explanation per sampled activation."""
    prepare_runtime_environment(config)
    logger = get_logger("verbalize")
    bundle = load_activation_bundle(config["paths"]["sampled_npz"])
    logger.info("Loaded %d sampled activations", len(bundle.activations))
    neighbors = nearest_neighbor_indices(bundle.activations, config["sampling"]["k_neighbors"])
    logger.info("Computed top-%d neighbors for neighborhood prompting", config["sampling"]["k_neighbors"])

    generator = None
    if config["verbalization"]["backend"] == "generator" and config["verbalization"]["generator_model"]:
        generator_model = config["verbalization"]["generator_model"]
        cache_dir = config["paths"].get("hf_models_cache")
        logger.info("Loading generator verbalizer '%s' into local cache: %s", generator_model, cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(
            generator_model,
            cache_dir=cache_dir,
            local_files_only=config["model"].get("local_files_only", False),
            revision=config["model"].get("revision", "main"),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info("Generator tokenizer had no pad token; using EOS token")
        model = AutoModelForCausalLM.from_pretrained(
            generator_model,
            cache_dir=cache_dir,
            local_files_only=config["model"].get("local_files_only", False),
            revision=config["model"].get("revision", "main"),
            torch_dtype=resolve_dtype(config["model"]["dtype"]),
        )
        device = resolve_device(config["model"]["device"])
        model.to(device)

        # Update model's generation config directly to avoid pipeline conflicts/deprecation warnings
        model.generation_config.max_new_tokens = config["verbalization"]["max_new_tokens"]
        model.generation_config.do_sample = False
        model.generation_config.num_return_sequences = 1
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.max_length = None

        # The generator is deliberately loaded through the same local cache policy
        # as the activation model, making secondary model dependence auditable.
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        forward_params = getattr(generator, "_forward_params", {})
        forward_params.pop("max_length", None)
        forward_params["max_new_tokens"] = config["verbalization"]["max_new_tokens"]
        logger.info("Using generator backend: %s on %s", generator_model, device)
    else:
        logger.info("Using heuristic verbalizer backend")

    rows = []
    prompts = []
    metadata = []

    for idx in range(len(bundle.activations)):
        # Build all prompts first so batched generation can stream over a stable list.
        neighbor_ids = neighbors[idx].tolist()
        neighbor_contexts = [bundle.contexts[n] for n in neighbor_ids]
        neighbor_examples = [
            f"token={bundle.tokens[n]!r}, layer={int(bundle.layers[n])}, context={bundle.contexts[n]}"
            for n in neighbor_ids
        ]
        prompt = build_prompt(bundle.tokens[idx], bundle.contexts[idx], neighbor_examples)
        prompts.append(prompt)
        metadata.append(
            {
                "index": idx,
                "layer": int(bundle.layers[idx]),
                "token": bundle.tokens[idx],
                "context": bundle.contexts[idx],
                "neighbors": neighbor_contexts,
                "neighbor_examples": neighbor_examples,
                "prompt": prompt,
            }
        )

    if generator is None:
        for i, m in enumerate(metadata):
            explanation = heuristic_explanation(m["token"], m["context"], m["neighbors"])
            rows.append({**m, "explanation": explanation})
    else:
        logger.info("Starting batched verbalization for %d samples", len(prompts))
        # Batch size from training config as a reasonable default for inference
        batch_size = config["training"].get("batch_size", 32)
        
        # Use a generator for the pipeline to enable internal batching
        def prompt_iterator():
            for p in prompts:
                yield p

        generated_outputs = generator(prompt_iterator(), batch_size=batch_size)
        
        for i, output in enumerate(generated_outputs):
            generated_text = output[0]["generated_text"]
            prompt = prompts[i]
            explanation = extract_generated_explanation(generated_text, prompt)
            rows.append({**metadata[i], "explanation": explanation})
            
            if (i + 1) % 100 == 0 or i == len(prompts) - 1:
                logger.info("Generated %d/%d explanations", i + 1, len(prompts))

    save_json(config["paths"]["explanations_json"], rows)
    logger.info("Saved explanations to %s", config["paths"]["explanations_json"])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(config)


if __name__ == "__main__":
    main()
