#!/bin/bash
#SBATCH --job-name=btp-cold-start
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- Cold-Start Data Generation + Supervised Training
# ============================================================================
# Phase 1 of the pipeline:
#   1. Generate cold-start dataset by sampling random MAS topologies
#      and retaining the successful ones.
#   2. Train Hetero-Designer with supervised learning (teacher forcing).
#
# The checkpoint is saved to checkpoints/best_cold_start.pt
#
# Submit:  sbatch run_cold_start.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "  Hetero-Designer -- Cold-Start Training"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Time:      $(date)"
echo "============================================================"

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "--- Running cold-start phase ---"
python run_full_pipeline.py cold-start \
    --max-queries 0 \
    --candidates-per-query 4 \
    --cold-epochs 30 \
    --cold-batch-size 16 \
    --save-dir checkpoints

echo ""
echo "============================================================"
echo "  Cold-start training complete at $(date)"
echo "  Checkpoint: checkpoints/best_cold_start.pt"
echo "============================================================"
