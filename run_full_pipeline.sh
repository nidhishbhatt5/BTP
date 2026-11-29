#!/bin/bash
#SBATCH --job-name=btp-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- Full Pipeline (all 3 phases in one job)
# ============================================================================
# Runs cold-start -> RL -> evaluation sequentially in a single SLURM job.
# Use this to run everything overnight in one go.
#
# Submit:  sbatch run_full_pipeline.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "  Hetero-Designer -- Full Pipeline"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Started:   $(date)"
echo "============================================================"

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# ------------------------------------------------------------------
# Phase 1: Cold-Start
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 1/3: Cold-Start Training"
echo "========================================="
python run_full_pipeline.py cold-start \
    --max-queries 0 \
    --candidates-per-query 4 \
    --cold-epochs 30 \
    --cold-batch-size 16 \
    --save-dir checkpoints

# ------------------------------------------------------------------
# Phase 2: RL Fine-Tuning
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 2/3: RL Fine-Tuning"
echo "========================================="
python run_full_pipeline.py rl \
    --checkpoint checkpoints/best_cold_start.pt \
    --max-queries 0 \
    --rl-epochs 10 \
    --samples-per-query 5 \
    --save-dir checkpoints

# ------------------------------------------------------------------
# Phase 3: Evaluation
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 3/3: GSM8K Evaluation"
echo "========================================="
python run_full_pipeline.py evaluate \
    --checkpoint checkpoints/latest_rl.pt \
    --max-test 200 \
    --output-dir results

echo ""
echo "============================================================"
echo "  Full pipeline complete at $(date)"
echo "  Checkpoints: checkpoints/"
echo "  Results:     results/"
echo "============================================================"
