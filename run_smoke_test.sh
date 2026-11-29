#!/bin/bash
#SBATCH --job-name=btp-smoke
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- Smoke Test
# ============================================================================
# Verifies that all modules import correctly and the pipeline can generate
# and execute a graph on a single example.
#
# Submit:  sbatch run_smoke_test.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Load CUDA runtime so PyTorch can see the GPU
# Run `module avail cuda` on the HPC to see the exact version string
module load cuda 2>/dev/null || true

source venv/bin/activate

# Cache directories (same as setup_hpc.sh)
export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "  Hetero-Designer -- Smoke Test"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Time:      $(date)"
echo "============================================================"

# Show GPU info
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "--- Running smoke checks ---"
python run_btp.py smoke

echo ""
echo "--- Running two-example test with mock LLMs ---"
python run_btp.py two --llm-mode mock

echo ""
echo "--- Running two-example test with open-source LLMs ---"
python run_btp.py two --llm-mode auto

echo ""
echo "============================================================"
echo "  Smoke test complete at $(date)"
echo "============================================================"
