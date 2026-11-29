"""Run one GSM8K example with a small Qwen model and the graph designer.

Usage from the BTP directory:
    python run_qwen_small_test.py
    python run_qwen_small_test.py --model Qwen/Qwen2.5-0.5B-Instruct
    python run_qwen_small_test.py --device cpu

The graph designer is freshly initialized unless --checkpoint is supplied.
CUDA is selected automatically when available.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.base_llm import HuggingFaceLLM
from agents.executor import MASExecutor
from agents.llm_pool import LLMPool
from configs.default_config import HeteroDesignerConfig
from data.gsm8k_loader import GSM8KLoader
from models.hetero_designer import HeteroDesigner
from roles.roles import ROLE_POOL


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one GSM8K example with a small Qwen model."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model ID (default: Qwen/Qwen2.5-0.5B-Instruct)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device; auto selects CUDA when available.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Optional trained HeteroDesigner checkpoint (.pt).",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")

    config = HeteroDesignerConfig()
    config.device = device

    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    qwen = HuggingFaceLLM(
        model_name=args.model,
        display_name=args.model.rsplit("/", 1)[-1],
        description="A small Qwen instruction-tuned model for mathematical reasoning.",
        cost_per_token=config.llm_costs_per_token[0],
        device=device,
    )
    pool = LLMPool([qwen])

    designer = HeteroDesigner(config)
    designer_mode = "randomly initialized graph encoder/designer"
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        state = torch.load(checkpoint_path, map_location=device)
        designer.load_state_dict(state.get("model_state_dict", state))
        designer_mode = f"trained graph designer: {checkpoint_path}"

    loader = GSM8KLoader(config)
    example = loader.get_test(max_samples=1)[0]
    role_descriptions = get_role_descriptions()

    graph = designer.generate(
        example["question"],
        pool.get_descriptions(),
        role_descriptions,
        greedy=True,
    )
    result = MASExecutor(pool, config).execute(graph, example["question"])

    print(f"Model: {args.model}")
    print(f"Graph: {designer_mode}")
    print(f"Question: {example['question']}")
    print(f"Expected answer: {example['numeric_answer']}")
    print(f"Generated graph: {graph}")
    print(f"Raw generated answer: {result.final_answer}")
    print(f"Extracted answer: {result.extracted_answer}")
    print(f"Total cost: {result.total_cost}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
