#!/bin/bash
# Reproduce ReGAIN on Molmo2-4B on one machine with 8 GPUs (SCHEDULER=local in .env).
# On an SGE cluster, run the steps below one at a time, each after the previous jobs finish.
#   bash scripts/reproduce.sh
# Run from anywhere, with the molmo2 conda env active and .env filled in (including SSV2_DIR).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -a; source .env; set +a
: "${SSV2_DIR:?set SSV2_DIR in .env to the folder with the Something-Something v2 parts (manual download, see data/README.md)}"
[ "${SCHEDULER:-local}" = local ] || { echo "SCHEDULER=$SCHEDULER: run the steps of this script one at a time" >&2; exit 1; }
RUN=${RUN:-molmo2_4b_regain}

# 1. Training videos (only the videos are used, never their labels or captions) and benchmarks
bash data/download_all.sh
bash data/download_ssv2.sh "$SSV2_DIR"
bash data/build_videos.sh
python eval/download_benchmarks.py

# 2. Baseline captions for the KL term (one shard per GPU, then merged), and a check that every clip is ready
python -m regain.submit captions --gpus 8
python -m regain.submit check

# 3. Training: 8 GPUs, 512 clips per step, 2 epochs = 203 steps
bash scripts/train.sh --gpus 8 --name "$RUN"

# 4. TimeBlind + Vinoground: the baseline and the last checkpoint (one GPU each)
bash scripts/eval.sh --benchmarks timeblind,vinoground
bash scripts/eval.sh --benchmarks timeblind,vinoground --adapter "$RUNS_ROOT/$RUN/checkpoints/step_203"
