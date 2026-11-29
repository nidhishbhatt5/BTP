#!/bin/bash
#SBATCH --job-name=btp-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- Full GSM8K run  (7473 train / 1319 test)
# ============================================================================
# Expected wall-clock time with Hugging Face Transformers:  48+ hours (may time out)
#
# Only submit this after the quarter-scale run succeeds and the
# quarter-scale results show the runtime fits the available allocation.
#
# Submit:  sbatch run_pipeline_full.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Expose locally extracted Python.h headers if python3-dev is not system-installed
if [ -d "pydev/usr/include" ]; then
    export CPATH="$(pwd)/pydev/usr/include:$(pwd)/pydev/usr/include/python3.12:$(pwd)/pydev/usr/include/x86_64-linux-gnu/python3.12:${CPATH:-}"
    export C_INCLUDE_PATH="$CPATH"
fi

SCALE="full"
SAVE_DIR="checkpoints/${SCALE}"
RESULTS_DIR="results/${SCALE}"
mkdir -p "$SAVE_DIR" "$RESULTS_DIR" logs

echo "============================================================"
echo "  Hetero-Designer -- Full GSM8K Run"
echo "  Scale:     ${SCALE}  (7473 train / 1319 test)"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Started:   $(date)"
echo "============================================================"

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
if [ -f "MAS/masrouter/preflight_hpc.py" ]; then
    python MAS/masrouter/preflight_hpc.py
fi

# ------------------------------------------------------------------
# Phase 1: Cold-Start
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 1/3: Cold-Start  [scale=${SCALE}]"
echo "========================================="
python run_full_pipeline.py cold-start \
    --scale "${SCALE}" \
    --candidates-per-query 4 \
    --cold-epochs 30 \
    --cold-batch-size 16 \
    --save-dir "${SAVE_DIR}"

# ------------------------------------------------------------------
# Phase 2: RL Fine-Tuning
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 2/3: RL Fine-Tuning  [scale=${SCALE}]"
echo "========================================="
python run_full_pipeline.py rl \
    --scale "${SCALE}" \
    --checkpoint "${SAVE_DIR}/best_cold_start.pt" \
    --rl-epochs 10 \
    --samples-per-query 5 \
    --save-dir "${SAVE_DIR}"

# ------------------------------------------------------------------
# Phase 3: Evaluation
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 3/3: Evaluation  [scale=${SCALE}]"
echo "========================================="
python run_full_pipeline.py evaluate \
    --scale "${SCALE}" \
    --checkpoint "${SAVE_DIR}/latest_rl.pt" \
    --output-dir "${RESULTS_DIR}"

echo ""
echo "============================================================"
echo "  Full GSM8K run complete at $(date)"
echo "  Checkpoints: ${SAVE_DIR}/"
echo "  Results:     ${RESULTS_DIR}/evaluation_results.json"
echo "============================================================"
