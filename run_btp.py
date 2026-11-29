"""Unified BTP verification and experiment runner.

Run from the BTP directory:
    python run_btp.py smoke
    python run_btp.py two --checkpoint checkpoints/latest.pt
    python run_btp.py full --max-train 100 --max-test 20

The script never silently claims that a trained model or open-source LLMs were
used: it prints the selected/fallback mode.  Use --llm-mode opensource to make
an unavailable open-source model an error instead of falling back to mocks.
"""

from __future__ import annotations

import argparse
import random
import sys
import traceback
from pathlib import Path
from typing import Iterable, Optional

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.executor import MASExecutor
from agents.llm_pool import LLMPool
from configs.default_config import HeteroDesignerConfig
from data.gsm8k_loader import GSM8KLoader
from evaluation.evaluator import Evaluator
from models.hetero_designer import GraphSpec, HeteroDesigner
from roles.roles import ROLE_POOL, get_role_descriptions


def config_for_cpu() -> HeteroDesignerConfig:
    config = HeteroDesignerConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    return config


def role_descriptions() -> list[str]:
    return get_role_descriptions()


def make_pool(config: HeteroDesignerConfig, mode: str) -> tuple[LLMPool, str]:
    """Build an open-source pool, or use mocks when auto mode cannot do so."""
    if mode == "mock":
        return LLMPool.from_config(config, use_mock=True), "mock"

    try:
        pool = LLMPool.from_config(config, use_mock=False)
        # HuggingFaceLLM loads each model lazily on first generate().
        # Probe every model so auto mode can fall back before evaluation.
        for index in range(pool.size()):
            pool.get_llm(index).generate(
                "Return only the number for 1 + 1.", max_tokens=8
            )
        return pool, "HuggingFace (weights loaded)"
    except Exception as exc:
        if mode == "opensource":
            raise RuntimeError(f"Open-source LLM pool unavailable: {exc}") from exc
        print(f"[fallback] Open-source Hugging Face LLM pool unavailable: {exc}")
        return LLMPool.from_config(config, use_mock=True), "mock fallback"


def load_designer(config: HeteroDesignerConfig, checkpoint: Optional[str]) -> tuple[Optional[HeteroDesigner], str]:
    """Load a trained designer checkpoint when supplied and readable."""
    try:
        designer = HeteroDesigner(config)
    except Exception as exc:
        print(f"[fallback] Graph encoder/designer unavailable: {exc}")
        return None, "random graph fallback"

    if not checkpoint:
        return designer, "untrained designer (no checkpoint supplied)"

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    if not checkpoint_path.exists():
        print(f"[fallback] Checkpoint not found: {checkpoint_path}")
        return designer, "untrained designer (checkpoint missing)"

    try:
        state = torch.load(checkpoint_path, map_location=config.device)
        state_dict = state.get("model_state_dict", state)
        designer.load_state_dict(state_dict)
        return designer, f"trained designer: {checkpoint_path}"
    except Exception as exc:
        print(f"[fallback] Could not load checkpoint {checkpoint_path}: {exc}")
        return designer, "untrained designer (checkpoint invalid)"


def random_graph(config: HeteroDesignerConfig, llm_count: int, role_count: int) -> GraphSpec:
    """Create a valid small DAG when the learned designer is unavailable."""
    count = max(1, min(config.max_agents, 2))
    nodes = [(random.randrange(max(1, llm_count)), random.randrange(max(1, role_count))) for _ in range(count)]
    edges = [(index - 1, index) for index in range(1, count)]
    return GraphSpec(nodes=nodes, edges=edges)


def generate_graph(designer: Optional[HeteroDesigner], query: str, config: HeteroDesignerConfig, pool: LLMPool) -> tuple[GraphSpec, str]:
    if designer is None:
        return random_graph(config, pool.size(), len(ROLE_POOL)), "random graph fallback"
    try:
        graph = designer.generate(query, pool.get_descriptions(), role_descriptions(), greedy=True)
        return graph, "graph encoder/designer"
    except Exception as exc:
        print(f"[fallback] Graph generation failed: {exc}")
        return random_graph(config, pool.size(), len(ROLE_POOL)), "random graph fallback"


def run_smoke() -> int:
    """Import and instantiate every BTP module, then execute one graph."""
    from _smoke_check import checks

    failures = 0
    for name, statement in checks:
        try:
            exec(statement, {})
            print(f"OK   {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    config = config_for_cpu()
    pool = LLMPool.from_config(config, use_mock=True)
    designer = HeteroDesigner(config)
    graph = designer.generate("What is 2 + 2?", pool.get_descriptions(), role_descriptions(), greedy=True)
    result = MASExecutor(pool, config).execute(graph, "What is 2 + 2?")
    print(f"execution: graph={graph.num_agents()} agents, answer={result.extracted_answer}")
    return 1 if failures else 0


def run_two(args: argparse.Namespace) -> int:
    config = config_for_cpu()
    pool, llm_mode = make_pool(config, args.llm_mode)
    designer, designer_mode = load_designer(config, args.checkpoint)
    examples = GSM8KLoader(config).get_test(max_samples=2)
    executor = MASExecutor(pool, config)

    print(f"LLMs: {llm_mode}")
    print(f"Designer: {designer_mode}")
    for index, example in enumerate(examples, 1):
        graph, graph_mode = generate_graph(designer, example["question"], config, pool)
        try:
            result = executor.execute(graph, example["question"])
            print(f"[{index}] graph={graph_mode}, agents={graph.num_agents()}, expected={example['numeric_answer']}, predicted={result.extracted_answer}")
        except Exception as exc:
            print(f"[{index}] execution failed: {type(exc).__name__}: {exc}")
    return 0


def run_full(args: argparse.Namespace) -> int:
    config = config_for_cpu()
    pool, llm_mode = make_pool(config, args.llm_mode)
    designer, designer_mode = load_designer(config, args.checkpoint)
    loader = GSM8KLoader(config)
    all_train = loader.get_train(max_samples=args.max_train)
    all_test = loader.get_test(max_samples=args.max_test)

    # Preserve an explicit 80/20 split even when capped for a quick run.
    combined = all_train + all_test
    random.Random(config.seed).shuffle(combined)
    split = max(1, int(len(combined) * 0.8))
    train_data, test_data = combined[:split], combined[split:]
    if not test_data:
        test_data = train_data[-1:]
        train_data = train_data[:-1]

    print(f"LLMs: {llm_mode}")
    print(f"Designer: {designer_mode}")
    print(f"80/20 split: train={len(train_data)}, test={len(test_data)}")

    if designer is None:
        print("No learned designer available; evaluating random graph fallback.")
        evaluator = Evaluator(config, pool)
        results = evaluator.evaluate_all(test_data, verbose=True)
    else:
        evaluator = Evaluator(config, pool, designer=designer)
        results = evaluator.evaluate_all(test_data, verbose=True)
    evaluator.print_results(results)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BTP smoke checks and GSM8K experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("smoke", help="Import, connect, and execute BTP modules without training")

    for command, help_text in (("two", "Run two GSM8K examples"), ("full", "Run an 80/20 GSM8K evaluation")):
        sub = subparsers.add_parser(command, help=help_text)
        sub.add_argument("--checkpoint", help="Path to a trained HeteroDesigner .pt checkpoint")
        sub.add_argument("--llm-mode", choices=("auto", "opensource", "mock"), default="auto")
        if command == "two":
            continue
        sub.add_argument("--max-train", type=int, default=None, help="Optional cap before making the 80/20 split")
        sub.add_argument("--max-test", type=int, default=None, help="Optional cap before making the 80/20 split")

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "smoke":
        return run_smoke()
    if args.command == "two":
        return run_two(args)
    return run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
