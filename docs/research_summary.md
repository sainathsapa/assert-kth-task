# ASSERT-KTH Research Summary

## Experiment

- Model: `HuggingFaceTB/SmolLM2-135M`
- Dataset: `roneneldan/TinyStories`
- Verbalizer: frozen heuristic/generator path
- Sampled activations: `1920`
- Python: `3.12`
- Runtime target: macOS on Apple Silicon / arm64, with PyTorch `auto` device selection and CPU fallback

## Hypothesis

This reproduction investigates whether high-fidelity natural-language reconstruction requires a learned semantic verbalizer, or whether lightweight heuristic verbalization is sufficient.

## Result Summary

| Method | FVE | Cosine | Neighbor Preservation | MSE |
|---|---:|---:|---:|---:|
| Language bottleneck | 0.0811 | 0.5832 | 0.0197 | 13377.6 |
| Context-only | 0.1172 | 0.3411 | 0.0136 | 12852.8 |
| Random explanation | 0.0007 | 0.5127 | 0.0058 | 14548.2 |
| Random projection | 0.9932 | 0.8767 | 0.7359 | 98.3 |
| Direct autoencoder | 0.9990 | 0.9562 | 0.8786 | 15.0 |

## Example Explanations

| Activation Contexts | Generated Explanation | Reconstruction Error |
|---|---|---:|
| `small stones... spiders... rabbit` / pond and turtle neighbor contexts | discourse contrast across nearby clauses | low, MSE 12.0 |
| `Papa explained it was like a game` / triangle-in-puddle neighbor | local semantic content implied by phrase | low, MSE 23.2 |
| `the prince was leaving... teacher said` / strange figure neighbor | local semantic content implied by phrase | low, MSE 27.1 |
| `Jack and Jill loved to match` / black record neighbor | local semantic content implied by phrase | medium, MSE 33.2 |
| `picnic in the park... favorite snack` / pumpkin garden neighbor | discourse contrast across nearby clauses | medium, MSE 57.6 |
| `Frank looked confused... reverse` / trip-packing neighbor | punctuation, clause boundaries, or discourse rhythm | high, MSE 361.6 |
| `Fluffy and Timmy played outside` / chalk drawing neighbor | entity identity or salient referential information | high, MSE 7869.4 |
| `What are you doing grandma?... adding yarn` / winter garden neighbor | local semantic content implied by phrase | high, MSE 686727.5 |

## Key Insight

Results suggest that verbalizer quality is the dominant factor limiting natural-language reconstruction fidelity. Numeric bottlenecks reconstruct the target activations well, while the language path remains much closer to weak text controls.

## Discussion

These results suggest that the principal challenge in natural-language autoencoding is not compression capacity, but semantic alignment between explanations and activation geometry. Numeric bottlenecks preserve variance extremely well, while heuristic explanations collapse diverse activations into semantically coarse descriptions. This indicates that natural language acts as a highly lossy bottleneck unless explanations are explicitly optimized for reconstruction fidelity.

## Limitations

- No RL-based verbalizer optimization.
- Small model scale relative to the original NLA setup.
- Limited activation dataset and single-seed evaluation.
- Frozen sentence-embedding bottleneck.
- No iterative explanation refinement.

## Future Work

Future work should replace heuristic verbalization with RL optimization, train jointly optimized explanation embeddings, investigate sparse autoencoder latents, and evaluate whether chain-of-thought or iterative explanations improve reconstruction fidelity.
