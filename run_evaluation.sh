#!/bin/bash
#SBATCH --job-name=btp-eval
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- Full Evaluation on GSM8K
# ============================================================================
# Phase 3 of the pipeline:
#   Evaluate all 6 baselines on the GSM8K test set:
#     1. Single best LLM
#     2. Homogeneous chain (same LLM repeated)
#     3. Heterogeneous chain (fixed LLM order)
#     4. Random heterogeneous topology
#     5. Hetero-Designer (cold-start only)
#     6. Hetero-Designer (cold-start + RL)
#
# Submit:  sbatch run_evaluation.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "  Hetero-Designer -- GSM8K Evaluation"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Time:      $(date)"
echo "============================================================"

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "--- Running evaluation ---"
python run_full_pipeline.py evaluate \
    --checkpoint checkpoints/latest_rl.pt \
    --max-test 200 \
    --output-dir results

echo ""
echo "============================================================"
echo "  Evaluation complete at $(date)"
echo "  Results saved to: results/"
echo "============================================================"
