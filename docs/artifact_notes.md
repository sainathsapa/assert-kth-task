# Artifact Notes

ASSERT-KTH is organized as a local-first research artifact. Runtime state is not expected to live in hidden global caches; the configuration redirects datasets, model downloads, checkpoints, metrics, figures, logs, and run manifests into the repository tree.

Primary review entry points:

- `assert_kth.ipynb`: canonical executable research notebook.
- `configs/default.yaml`: canonical experiment configuration.
- `experiments/manifests/`: timestamped run manifests.
- `data/metadata/`: model, tokenizer, and cache diagnostics.
- `outputs/reports/`: exported research summaries.
- `outputs/tables/`: CSV tables for metric review.
- `outputs/figures/`: publication-style diagnostic plots.

The previous walkthrough notebook is retained in `notebooks/archive/` only as historical provenance.
