#!/bin/bash -l
#$ -P your_project
#$ -N regain_eval
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=48G
#$ -pe omp 4
#$ -l h_rt=06:00:00
#$ -j y
#$ -cwd
#$ -o logs/
# Set your SGE project (and adapt the -l resources to your cluster) above, then submit from the repo root (mkdir -p logs first):
#   qsub jobs/eval.sh                                                     # baseline Molmo2-4B
#   qsub -v ADAPTER=<run folder>/checkpoints/step_203 jobs/eval.sh        # a trained adapter
#   qsub -v ADAPTER=...,BENCHMARKS=timeblind+vinoground jobs/eval.sh      # '+' between benchmarks (qsub -v splits on ',')
set -euo pipefail
set -a; [ -f .env ] && source .env; set +a
${CONDA_SETUP:-}
conda activate molmo2
nvidia-smi -L
bash scripts/eval.sh --benchmarks "$(tr + , <<< "${BENCHMARKS:-timeblind}")" ${ADAPTER:+--adapter "$ADAPTER"}
