#!/bin/bash
# ============================================================================
# Hetero-Designer HPC Setup Script
# ============================================================================
# Run this ONCE on the login node (which has internet access) to:
#   1. Create a Python virtual environment
#   2. Install all pip dependencies
#   3. Pre-download HuggingFace models and datasets
#   4. Create necessary directories
#
# Usage:
#   cd /scratch/data/divyasaxena_rs/Nidhish_internship/BTP
#   bash setup_hpc.sh
#
# After this, all SLURM jobs can run fully offline.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  Hetero-Designer -- HPC Setup"
echo "  Working directory: $(pwd)"
echo "============================================================"

# ------------------------------------------------------------------
# 1. Create virtual environment
# ------------------------------------------------------------------
if [ ! -d "venv" ]; then
    echo ""
    echo "[Step 1/4] Creating Python virtual environment..."
    python3 -m venv venv
    echo "  venv created."
else
    echo ""
    echo "[Step 1/4] venv already exists, skipping creation."
fi

source venv/bin/activate
echo "  Python: $(which python)"
echo "  Version: $(python --version)"

# ------------------------------------------------------------------
# 2. Install dependencies
# ------------------------------------------------------------------
echo ""
echo "[Step 2/4] Installing pip dependencies..."
pip install --upgrade pip
# Pin PyTorch to CUDA 12.1, supported by the cluster's CUDA 12.2 / driver 535.
pip install -r requirements.txt

echo "  Dependencies installed."

# ------------------------------------------------------------------
# 3. Set up cache directories
# ------------------------------------------------------------------
echo ""
echo "[Step 3/4] Creating directories..."

# HuggingFace cache inside the project (scratch space is fast + large)
export HF_HOME="${SCRIPT_DIR}/.hf_cache"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence-transformers"

mkdir -p logs
mkdir -p checkpoints
mkdir -p results
mkdir -p "$HF_HOME"
mkdir -p "$SENTENCE_TRANSFORMERS_HOME"

echo "  HF_HOME = $HF_HOME"
echo "  logs/, checkpoints/, results/ created."

# ------------------------------------------------------------------
# 4. Pre-download models and datasets
# ------------------------------------------------------------------
echo ""
echo "[Step 4/4] Downloading models and datasets (this may take a while)..."
python download_models.py

echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "    1. sbatch run_smoke_test.sh     (verify everything works)"
echo "    2. sbatch run_cold_start.sh     (generate data + train)"
echo "    3. sbatch run_rl_training.sh    (RL fine-tuning)"
echo "    4. sbatch run_evaluation.sh     (evaluate all baselines)"
echo ""
echo "  Or run the full pipeline at once:"
echo "    sbatch run_full_pipeline.sh"
echo "============================================================"
