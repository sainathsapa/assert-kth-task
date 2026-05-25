#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

FRESH=0
SKIP_INSTALL=0

usage() {
  cat <<'EOF'
Usage: ./setup.sh [--fresh] [--skip-install]

Options:
  --fresh         Remove generated runtime artifacts before setup.
                  This deletes local caches, checkpoints, outputs, models,
                  experiment traces, Python caches, and notebook checkpoints.
                  It does not delete source code, configs, tests, README, or
                  the canonical root notebook.
  --skip-install  Recreate the repository runtime directories without
                  installing Python dependencies.
  -h, --help      Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --fresh)
      FRESH=1
      ;;
    --skip-install)
      SKIP_INSTALL=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[setup] unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [ "$FRESH" -eq 1 ]; then
  echo "[setup] removing generated runtime artifacts"
  rm -rf \
    data/huggingface \
    data/matplotlib \
    data/raw \
    data/processed \
    data/metadata \
    checkpoints \
    results \
    figures \
    outputs \
    models \
    experiments/manifests \
    experiments/comparisons \
    .pytest_cache \
    .mypy_cache \
    .ruff_cache \
    .ipynb_checkpoints
  find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
  find . -name .DS_Store -delete
fi

echo "[setup] creating project directories"
mkdir -p \
  data/raw \
  data/processed \
  data/metadata \
  models/downloaded/huggingface \
  models/downloaded/tokenizers \
  models/checkpoints/reconstructor \
  models/checkpoints/autoencoder \
  models/checkpoints/random_projection \
  models/checkpoints/context_only \
  models/checkpoints/random_explanation \
  outputs/figures \
  outputs/tables \
  outputs/reports \
  outputs/logs \
  outputs/metrics \
  experiments/manifests \
  experiments/comparisons

for dir in \
  data/raw data/processed data/metadata \
  models/downloaded models/checkpoints \
  outputs/figures outputs/tables outputs/reports outputs/logs outputs/metrics \
  experiments/manifests experiments/comparisons
do
  touch "$dir/.gitkeep"
done

if [ "$SKIP_INSTALL" -eq 0 ]; then
  if [ ! -d ".venv" ]; then
    echo "[setup] creating python3.12 virtual environment"
    python3.12 -m venv .venv
  fi

  echo "[setup] upgrading pip"
  ./.venv/bin/pip install --upgrade pip

  echo "[setup] installing python dependencies"
  ./.venv/bin/pip install -r requirements.txt
  ./.venv/bin/pip install -e .

  echo "[setup] installing jupyter kernel"
  ./.venv/bin/python3.12 -m ipykernel install --user --name assert-kth --display-name "Python (assert-kth)"
else
  echo "[setup] skipping dependency installation"
fi

cat <<'EOF'
[setup] environment ready

Recommended next steps:
  1. Open README.md for the full research workflow.
  2. Run the pipeline with:
       ./.venv/bin/python3.12 -m assert_kth.cli --config configs/default.yaml
  3. Open assert_kth.ipynb for the canonical research notebook.

Fresh reset:
  ./setup.sh --fresh
EOF
