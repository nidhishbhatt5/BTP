#!/bin/bash
#SBATCH --job-name=btp-rl
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- RL Fine-Tuning (REINFORCE)
# ============================================================================
# Phase 2 of the pipeline:
#   1. Load the cold-start checkpoint.
#   2. Fine-tune with REINFORCE:  R(G) = P(G) - lambda * C(G)
#   3. Save the final checkpoint.
#
# Requires: checkpoints/best_cold_start.pt (from run_cold_start.sh)
#
# Submit:  sbatch run_rl_training.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "  Hetero-Designer -- RL Fine-Tuning"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Time:      $(date)"
echo "============================================================"

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "--- Running RL fine-tuning phase ---"
python run_full_pipeline.py rl \
    --checkpoint checkpoints/best_cold_start.pt \
    --max-queries 50 \
    --rl-epochs 10 \
    --samples-per-query 5 \
    --save-dir checkpoints

echo ""
echo "============================================================"
echo "  RL fine-tuning complete at $(date)"
echo "  Checkpoint: checkpoints/latest_rl.pt"
echo "============================================================"
