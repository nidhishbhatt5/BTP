#!/bin/bash
#SBATCH --job-name=mas-hetero
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# MASRouter vs Hetero-Designer GSM8K Core Comparison Pipeline
# Submit: sbatch run_mas_hetero_comparison.sh
# ============================================================================
set -euo pipefail

BTP_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$BTP_DIR"

if [ -d "$BTP_DIR/venv" ]; then
    source "$BTP_DIR/venv/bin/activate"
fi
PYTHON_BIN="${PYTHON:-python3}"

export HF_HOME="${BTP_DIR}/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Prevent numerical libraries from spawning excessive threads
export OMP_NUM_THREADS="${HPC_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${HPC_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${HPC_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${HPC_NUM_THREADS:-1}"

mkdir -p "$BTP_DIR/logs"
mkdir -p "$BTP_DIR/results/mas_hetero_comparison"

echo "============================================================"
echo "  MASRouter vs Hetero-Designer Comparison Pipeline"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Time:      $(date)"
echo "============================================================"

# Try pip install if online; skip if on offline compute node
"$PYTHON_BIN" -m pip install -r "$BTP_DIR/MAS/requirements.txt" 2>/dev/null || true

MAS_DIR="$BTP_DIR/MAS/masrouter"
cd "$MAS_DIR"

echo "--- Running Preflight Check ---"
"$PYTHON_BIN" preflight_hpc.py

echo "--- Running Comparison Pipeline ---"
"$PYTHON_BIN" run_btp_comparison.py \
  --max-train "${MAX_TRAIN:-0}" \
  --max-test "${MAX_TEST:-0}" \
  --mas-epochs "${MAS_EPOCHS:-1}" \
  --hetero-cold-epochs "${HETERO_COLD_EPOCHS:-2}" \
  --hetero-rl-epochs "${HETERO_RL_EPOCHS:-1}" \
  --cold-candidates "${COLD_CANDIDATES:-4}" \
  --output-dir "${OUTPUT_DIR:-$BTP_DIR/results/mas_hetero_comparison}"

echo ""
echo "Comparison complete at $(date)"
echo "Results saved in results/mas_hetero_comparison/"
