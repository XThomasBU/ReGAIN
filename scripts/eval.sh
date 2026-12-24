#!/bin/bash
# Evaluate Molmo2-4B, with or without a ReGAIN adapter, on TimeBlind (default) and Vinoground. Uses one GPU.
#   bash scripts/eval.sh                                                  # baseline model
#   bash scripts/eval.sh --adapter <run folder>/checkpoints/step_203
#   bash scripts/eval.sh --adapter ... --benchmarks timeblind,vinoground
# Any option goes to eval/evaluate.py (see its --help).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset TRANSFORMERS_CACHE
exec python eval/evaluate.py "$@"
