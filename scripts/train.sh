#!/bin/bash
# Train ReGAIN on Molmo2-4B. Run from anywhere, with the molmo2 conda env active and .env filled in:
#   bash scripts/train.sh                      # full run: 8 GPUs, 203 steps, -> <RUNS_ROOT>/molmo2_4b_<timestamp>/
#   bash scripts/train.sh --smoke --gpus 2     # 2 optimizer steps, to check the setup
#   bash scripts/train.sh --dry_run            # write the run folder + job script only
#   bash scripts/train.sh --gpus 4 --set train.grad_accum=32     # other GPU counts: keep 4 x GPUs x grad_accum = 512
# Resume a stopped run: bash <run folder>/jobs/train.sh (SGE: qsub it)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m regain.submit train "$@"
