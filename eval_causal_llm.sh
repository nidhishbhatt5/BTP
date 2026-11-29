#!/bin/bash
#SBATCH --job-name=routellm-eval-causal
#SBATCH --partition=fat
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source venv/bin/activate

# causal_llm is a Llama-3-8B classifier -> needs a GPU and the gated base model
# meta-llama/Meta-Llama-3-8B (huggingface-cli login + access request).
export ROUTELLM_EMBEDDING_BACKEND=st
export ROUTELLM_EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
export ROUTELLM_CACHE_DIR=/scratch/data/divyasaxena_rs/Diwanshu_BTP/.routellm_cache
export HF_HOME="${HF_HOME:-/scratch/data/divyasaxena_rs/Diwanshu_BTP/RouteLLM/.hf_cache}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$HF_HOME/sentence-transformers}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p logs results "$ROUTELLM_CACHE_DIR"

for BM in mmlu gsm8k mt-bench; do
  echo "===== $BM ====="
  python -m routellm.evals.evaluate \
    --routers causal_llm \
    --benchmark "$BM" \
    --config config.example.yaml \
    --output results/
done
