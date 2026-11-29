#!/bin/bash
#SBATCH --job-name=btp-quarter
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# ============================================================================
# Hetero-Designer -- 1/4th scale run  (~1868 train / 330 test)
# ============================================================================
# Hugging Face Transformers run; the former 10-hour limit was too short for
# observed cold-start generation times at this scale.
#
# Use this after the 1/10th run validates the pipeline.
# Gives statistically meaningful accuracy numbers while staying within
# a normal overnight SLURM slot.
#
# Submit:  sbatch run_pipeline_quarter.sh
# ============================================================================
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source venv/bin/activate
PYTHON="${VIRTUAL_ENV}/bin/python"

export HF_HOME="$(pwd)/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Expose locally extracted Python.h headers if python3-dev is not system-installed
if [ -d "pydev/usr/include" ]; then
    export CPATH="$(pwd)/pydev/usr/include:$(pwd)/pydev/usr/include/python3.12:$(pwd)/pydev/usr/include/x86_64-linux-gnu/python3.12:${CPATH:-}"
    export C_INCLUDE_PATH="$CPATH"
fi

SCALE="quarter"
SAVE_DIR="checkpoints/${SCALE}"
RESULTS_DIR="results/${SCALE}"
mkdir -p "$SAVE_DIR" "$RESULTS_DIR"

echo "============================================================"
echo "  Hetero-Designer -- 1/4th Scale Run"
echo "  Scale:     ${SCALE}  (~1868 train / 330 test)"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      ${SLURM_NODELIST:-$(hostname)}"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-none}"
echo "  Started:   $(date)"
echo "============================================================"

if [ -f "MAS/masrouter/preflight_hpc.py" ]; then
    "$PYTHON" -u MAS/masrouter/preflight_hpc.py
else
    "$PYTHON" -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
fi

# ------------------------------------------------------------------
# Phase 1: Cold-Start
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 1/3: Cold-Start  [scale=${SCALE}]"
echo "========================================="
"$PYTHON" -u run_full_pipeline.py cold-start \
    --scale "${SCALE}" \
    --candidates-per-query 4 \
    --cold-epochs 30 \
    --cold-batch-size 16 \
    --save-dir "${SAVE_DIR}"
test -s "${SAVE_DIR}/best_cold_start.pt" || {
    echo "ERROR: cold-start did not produce ${SAVE_DIR}/best_cold_start.pt" >&2
    exit 1
}

# ------------------------------------------------------------------
# Phase 2: RL Fine-Tuning
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 2/3: RL Fine-Tuning  [scale=${SCALE}]"
echo "========================================="
"$PYTHON" -u run_full_pipeline.py rl \
    --scale "${SCALE}" \
    --checkpoint "${SAVE_DIR}/best_cold_start.pt" \
    --rl-epochs 10 \
    --samples-per-query 5 \
    --save-dir "${SAVE_DIR}"
test -s "${SAVE_DIR}/latest_rl.pt" || {
    echo "ERROR: RL did not produce ${SAVE_DIR}/latest_rl.pt" >&2
    exit 1
}

# ------------------------------------------------------------------
# Phase 3: Evaluation
# ------------------------------------------------------------------
echo ""
echo "========================================="
echo "  Phase 3/3: Evaluation  [scale=${SCALE}]"
echo "========================================="
"$PYTHON" -u run_full_pipeline.py evaluate \
    --scale "${SCALE}" \
    --checkpoint "${SAVE_DIR}/latest_rl.pt" \
    --output-dir "${RESULTS_DIR}"
test -s "${RESULTS_DIR}/evaluation_results.json" || {
    echo "ERROR: evaluation did not produce ${RESULTS_DIR}/evaluation_results.json" >&2
    exit 1
}

echo ""
echo "============================================================"
echo "  1/4th scale run complete at $(date)"
echo "  Checkpoints: ${SAVE_DIR}/"
echo "  Results:     ${RESULTS_DIR}/evaluation_results.json"
echo "============================================================"
