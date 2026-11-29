"""Hetero-Designer full pipeline runner for HPC.

This script is what the SLURM job scripts call. It provides three
sub-commands that correspond to the three training/evaluation phases:

    python run_full_pipeline.py cold-start   [options]
    python run_full_pipeline.py rl           [options]
    python run_full_pipeline.py evaluate     [options]

Each phase can also be run independently with different hyperparameters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.llm_pool import LLMPool
from agents.executor import MASExecutor
from configs.default_config import HeteroDesignerConfig
from data.gsm8k_loader import GSM8KLoader
from data.cold_start_generator import ColdStartExample, ColdStartGenerator
from evaluation.evaluator import Evaluator
from models.hetero_designer import GraphSpec, HeteroDesigner
from roles.roles import get_role_descriptions
from training.cold_start_trainer import ColdStartTrainer
from training.rl_trainer import RLTrainer
from training.data_splits import split_cold_start_and_rl


def save_cold_start_data(path: Path, examples: list[ColdStartExample]) -> None:
    """Persist D_cold in a portable JSON format for the later RL job."""
    payload = [
        {
            "query": example.query,
            "nodes": example.graph.nodes,
            "edges": example.graph.edges,
            "ground_truth": example.ground_truth,
            "predicted_answer": example.predicted_answer,
            "cost": example.cost,
        }
        for example in examples
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_cold_start_data(path: Path) -> list[ColdStartExample]:
    """Restore persisted successful topologies for off-policy RL replay."""
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        ColdStartExample(
            query=example["query"],
            graph=GraphSpec(nodes=[tuple(node) for node in example["nodes"]],
                            edges=[tuple(edge) for edge in example["edges"]]),
            ground_truth=example["ground_truth"],
            predicted_answer=example["predicted_answer"],
            cost=float(example["cost"]),
        )
        for example in payload
    ]


def make_config() -> HeteroDesignerConfig:
    """Create config with auto device selection."""
    config = HeteroDesignerConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    return config


def make_pool(config: HeteroDesignerConfig, use_mock: bool = False) -> LLMPool:
    """Create a Hugging Face or mock LLM pool."""
    if use_mock:
        print("[Pool] Using mock LLMs.")
        return LLMPool.from_config(config, use_mock=True)

    try:
        pool = LLMPool.from_config(config, use_mock=False)
    except Exception as exc:
        raise RuntimeError(f"Could not create the Hugging Face LLM pool: {exc}") from exc

    print(f"[Pool] Hugging Face pool created ({pool.size()} models).")
    return pool


def load_designer(
    config: HeteroDesignerConfig,
    checkpoint: Optional[str] = None,
) -> HeteroDesigner:
    """Create a HeteroDesigner, optionally loading a checkpoint."""
    designer = HeteroDesigner(config)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    designer = designer.to(device)

    if checkpoint:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device)
            state_dict = state.get("model_state_dict", state)
            designer.load_state_dict(state_dict)
            print(f"[Designer] Loaded checkpoint: {ckpt_path}")
        else:
            print(f"[Designer] WARNING: Checkpoint not found: {ckpt_path}")
    else:
        print("[Designer] Initialized with random weights (no checkpoint).")

    return designer


# =========================================================================
# Phase 1: Cold-Start
# =========================================================================

def run_cold_start(args: argparse.Namespace) -> int:
    """Generate cold-start dataset and train with supervised learning."""
    print("\n" + "=" * 70)
    print("  Phase 1: Cold-Start Data Generation + Supervised Training")
    print("=" * 70)

    config = make_config()

    # Override config from args
    if args.cold_epochs:
        config.cold_start_epochs = args.cold_epochs
    if args.cold_batch_size:
        config.cold_start_batch_size = args.cold_batch_size
    if args.candidates_per_query:
        config.cold_start_attempts_per_agent_count = args.candidates_per_query

    pool = make_pool(config, use_mock=args.use_mock)
    designer = load_designer(config, args.checkpoint)
    loader = GSM8KLoader(config)

    all_train_data = loader.get_train()
    cold_queries, rl_queries = split_cold_start_and_rl(
        all_train_data, config.cold_start_data_ratio, config.seed
    )
    train_data = (
        cold_queries[:args.max_queries]
        if args.max_queries > 0 else cold_queries
    )
    print(
        f"[Data] 2:3 train split: D_cold={len(cold_queries)}, "
        f"D_RL={len(rl_queries)}; using {len(train_data)} cold-start queries."
    )

    # --- Step 1: Generate cold-start dataset ---
    print("\n--- Step 1: Generating cold-start dataset ---")
    t0 = time.time()

    generator = ColdStartGenerator(config, pool)
    cold_dataset = generator.generate(
        train_data,
        max_queries=None,
        attempts_per_agent_count=config.cold_start_attempts_per_agent_count,
        successes_per_query=config.cold_start_successes_per_query,
        verbose=True,
    )

    gen_time = time.time() - t0
    print(f"\n[ColdStart] Generated {len(cold_dataset)} training examples "
          f"in {gen_time:.1f}s.")

    if len(cold_dataset) == 0:
        print("[ColdStart] ERROR: No successful topologies found!")
        print("[ColdStart] Try increasing --candidates-per-query or using "
              "mock LLMs (--use-mock).")
        return 1

    # --- Step 2: Train ---
    print("\n--- Step 2: Supervised training (teacher forcing) ---")
    t0 = time.time()

    save_path = args.save_dir
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        save_cold_start_data(Path(save_path) / "cold_start_data.json", cold_dataset)
        print(f"[ColdStart] D_cold replay data saved to: {save_path}/cold_start_data.json")

    trainer = ColdStartTrainer(config, designer)
    losses = trainer.train(
        cold_dataset,
        epochs=config.cold_start_epochs,
        batch_size=config.cold_start_batch_size,
        save_path=save_path,
        verbose=True,
    )

    train_time = time.time() - t0
    print(f"\n[ColdStart] Training complete in {train_time:.1f}s.")
    print(f"[ColdStart] Final loss: {losses[-1]:.4f}")
    if save_path:
        print(f"[ColdStart] Checkpoints saved to: {save_path}/")

    # Save training log
    if save_path:
        log_path = os.path.join(save_path, "cold_start_log.json")
        with open(log_path, "w") as f:
            json.dump({
                "phase": "cold-start",
                "num_examples": len(cold_dataset),
                "cold_queries_used": len(train_data),
                "split_ratio": list(config.cold_start_data_ratio),
                "attempts_per_agent_count": config.cold_start_attempts_per_agent_count,
                "successful_graphs_per_query": config.cold_start_successes_per_query,
                "cold_cost_penalty": config.cold_start_cost_penalty,
                "epochs": config.cold_start_epochs,
                "losses": losses,
                "gen_time_s": gen_time,
                "train_time_s": train_time,
            }, f, indent=2)
        print(f"[ColdStart] Training log saved to: {log_path}")

    return 0


# =========================================================================
# Phase 2: RL Fine-Tuning
# =========================================================================

def run_rl(args: argparse.Namespace) -> int:
    """Fine-tune with REINFORCE after cold-start pre-training."""
    print("\n" + "=" * 70)
    print("  Phase 2: RL Fine-Tuning (REINFORCE)")
    print("=" * 70)

    config = make_config()

    if args.rl_epochs:
        config.rl_epochs = args.rl_epochs
    if args.samples_per_query:
        config.rl_samples_per_query = args.samples_per_query

    pool = make_pool(config, use_mock=args.use_mock)

    if not args.checkpoint:
        print("[RL] WARNING: No checkpoint specified. Starting from random "
              "weights. It is recommended to first run cold-start training.")
    designer = load_designer(config, args.checkpoint)

    loader = GSM8KLoader(config)
    all_train_data = loader.get_train()
    _, rl_queries = split_cold_start_and_rl(
        all_train_data, config.cold_start_data_ratio, config.seed
    )
    train_data = (
        rl_queries[:args.max_queries]
        if args.max_queries > 0 else rl_queries
    )
    print(f"[Data] D_RL={len(rl_queries)}; using {len(train_data)} RL queries.")

    cold_data_path = Path(args.save_dir) / "cold_start_data.json"
    cold_start_data = load_cold_start_data(cold_data_path)
    if cold_start_data:
        print(f"[RL] Loaded {len(cold_start_data)} D_cold trajectories for replay.")
    else:
        print("[RL] WARNING: D_cold replay file is missing or empty.")

    save_path = args.save_dir
    if save_path:
        os.makedirs(save_path, exist_ok=True)

    print("\n--- Running REINFORCE ---")
    t0 = time.time()

    rl_trainer = RLTrainer(config, designer, pool)
    stats = rl_trainer.train(
        train_data,
        epochs=config.rl_epochs,
        samples_per_query=config.rl_samples_per_query,
        max_queries_per_epoch=(args.max_queries if args.max_queries > 0 else None),
        save_path=save_path,
        cold_start_data=cold_start_data,
        verbose=True,
    )

    rl_time = time.time() - t0
    print(f"\n[RL] Training complete in {rl_time:.1f}s.")
    print(f"[RL] Final reward: {stats['epoch_rewards'][-1]:.4f}")
    print(f"[RL] Final accuracy: {stats['epoch_accuracy'][-1]:.2%}")

    # Save training log
    if save_path:
        log_path = os.path.join(save_path, "rl_log.json")
        with open(log_path, "w") as f:
            json.dump({
                "phase": "rl",
                "epochs": config.rl_epochs,
                "epoch_rewards": stats["epoch_rewards"],
                "epoch_accuracy": stats["epoch_accuracy"],
                "epoch_costs": stats["epoch_costs"],
                "replay_losses": stats["replay_losses"],
                "d_cold_examples": len(cold_start_data),
                "train_time_s": rl_time,
            }, f, indent=2)
        print(f"[RL] Training log saved to: {log_path}")

    return 0


# =========================================================================
# Phase 3: Evaluation
# =========================================================================

def run_evaluation(args: argparse.Namespace) -> int:
    """Evaluate Hetero-Designer and all baselines on GSM8K."""
    print("\n" + "=" * 70)
    print("  Phase 3: GSM8K Evaluation (6 Baselines)")
    print("=" * 70)

    config = make_config()
    pool = make_pool(config, use_mock=args.use_mock)
    designer = load_designer(config, args.checkpoint) if args.checkpoint else None
    loader = GSM8KLoader(config)

    test_data = loader.get_test(max_samples=args.max_test)
    print(f"[Data] Loaded {len(test_data)} test examples.")

    role_descs = get_role_descriptions()

    evaluator = Evaluator(
        config, pool,
        designer=designer,
        role_descriptions=role_descs,
    )

    print("\n--- Running all baselines ---")
    t0 = time.time()

    results = evaluator.evaluate_all(test_data, verbose=True)
    evaluator.print_results(results)

    eval_time = time.time() - t0
    print(f"\n[Eval] Evaluation complete in {eval_time:.1f}s.")

    # Save results
    output_dir = args.output_dir
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        results_data = {}
        for name, r in results.items():
            results_data[name] = {
                "accuracy": r.accuracy,
                "avg_cost": r.avg_cost,
                "avg_agents": r.avg_agents,
                "total": r.total,
                "correct": r.correct,
                "errors": r.errors,
            }

        results_path = os.path.join(output_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump(results_data, f, indent=2)
        print(f"[Eval] Results saved to: {results_path}")

    return 0


# =========================================================================
# CLI
# =========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hetero-Designer full pipeline runner for HPC."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Shared --scale argument description (added to each subparser below)
    scale_help = (
        "Dataset scale preset. "
        "'tenth' = 1/10 of GSM8K (747 train / 132 test), ~1-2 h on A30. "
        "'quarter' = 1/4 (1868 train / 330 test), ~3-6 h. "
        "'full' = entire GSM8K (7473 train / 1319 test), ~24-48 h. "
        "Overrides --max-queries and --max-test when set."
    )
    # --- cold-start ---
    cs = subparsers.add_parser(
        "cold-start",
        help="Generate cold-start data and train with supervised learning."
    )
    cs.add_argument("--scale", choices=["tenth", "quarter", "full"], default=None,
                     help=scale_help)
    cs.add_argument("--max-queries", type=int, default=0,
                     help="Max D_cold queries; 0 uses the full 40%% split (default)")
    cs.add_argument("--candidates-per-query", type=int, default=None,
                     help="Random topologies attempted per agent count (default: 4)")
    cs.add_argument("--cold-epochs", type=int, default=None,
                     help="Training epochs (default: from config)")
    cs.add_argument("--cold-batch-size", type=int, default=None,
                     help="Virtual batch size (default: from config)")
    cs.add_argument("--checkpoint", default=None,
                     help="Optional starting checkpoint")
    cs.add_argument("--save-dir", default="checkpoints",
                     help="Directory to save checkpoints (default: checkpoints/)")
    cs.add_argument("--use-mock", action="store_true",
                     help="Force mock LLMs (for testing)")

    # --- rl ---
    rl = subparsers.add_parser(
        "rl",
        help="Fine-tune with REINFORCE after cold-start."
    )
    rl.add_argument("--scale", choices=["tenth", "quarter", "full"], default=None,
                     help=scale_help)
    rl.add_argument("--checkpoint", default="checkpoints/best_cold_start.pt",
                     help="Cold-start checkpoint to load")
    rl.add_argument("--max-queries", type=int, default=0,
                     help="Max D_RL queries per epoch; 0 uses the full 60%% split (default)")
    rl.add_argument("--rl-epochs", type=int, default=None,
                     help="RL epochs (default: from config)")
    rl.add_argument("--samples-per-query", type=int, default=None,
                     help="Graphs sampled per query (default: from config)")
    rl.add_argument("--save-dir", default="checkpoints",
                     help="Directory to save checkpoints (default: checkpoints/)")
    rl.add_argument("--use-mock", action="store_true",
                     help="Force mock LLMs (for testing)")

    # --- evaluate ---
    ev = subparsers.add_parser(
        "evaluate",
        help="Evaluate all baselines on GSM8K test set."
    )
    ev.add_argument("--scale", choices=["tenth", "quarter", "full"], default=None,
                     help=scale_help)
    ev.add_argument("--checkpoint", default=None,
                     help="Trained designer checkpoint (optional)")
    ev.add_argument("--max-test", type=int, default=200,
                     help="Max test examples (default: 200)")
    ev.add_argument("--output-dir", default="results",
                     help="Directory to save results (default: results/)")
    ev.add_argument("--use-mock", action="store_true",
                     help="Force mock LLMs (for testing)")

    return parser


# GSM8K has 7473 train and 1319 test examples.
# The 2:3 cold/RL split means D_cold ~= 40% of train.
# Scale presets cap --max-queries (applied to D_cold and D_RL separately)
# and --max-test proportionally.
_SCALE_PRESETS = {
    #          (max_cold_queries, max_rl_queries, max_test)
    # 0 means "no cap — use the full split"
    "tenth":  (298,  447,  132),   # ~1/10  of GSM8K
    "quarter": (747, 1121,  330),   # ~1/4   of GSM8K
    "full":   (0,    0,      0),    # entire dataset (no cap)
}


def _apply_scale(args: argparse.Namespace) -> None:
    """
    If --scale is set, overwrite max_queries / max_test with preset values.

    Presets are based on GSM8K's 7473 train examples with the 2:3
    cold/RL split from the paper:
        tenth  ->  2989*0.40=~1196 cold queries capped at 298 for speed,
                   2989*0.60=~4484 RL queries capped at 447
        quarter -> ~747 cold, ~1121 RL
        full   ->  no cap (0 = use entire split)
    """
    scale = getattr(args, "scale", None)
    if scale is None:
        return
    max_cold, max_rl, max_test = _SCALE_PRESETS[scale]
    if args.command == "cold-start":
        args.max_queries = max_cold
    elif args.command == "rl":
        args.max_queries = max_rl
    elif args.command == "evaluate":
        args.max_test = max_test
    print(f"[Scale] Preset '{scale}': max_queries={getattr(args, 'max_queries', '-')}, "
          f"max_test={getattr(args, 'max_test', '-')}")


def main() -> int:
    args = build_parser().parse_args()

    # Apply scale preset before dispatching (may override max_queries/max_test)
    _apply_scale(args)

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    if args.command == "cold-start":
        return run_cold_start(args)
    elif args.command == "rl":
        return run_rl(args)
    elif args.command == "evaluate":
        return run_evaluation(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
