"""
============================================================================
Hetero-Designer — Default Configuration
============================================================================
All hyperparameters from the paper consolidated in a single dataclass.
Every other module imports from here so that experiments are reproducible
and parameter sweeps require changes in only one file.

Paper reference values (Section 4 / Appendix):
    semantic_dim    = 128       (output of the semantic encoder projections)
    graph_dim       = 256       (hidden size for the DAG encoder)
    bsformer_layers = 4         (number of Binary-Star Transformer layers)
    num_heads       = 4         (multi-head attention heads in BSFormer)
    max_agents      = 6         (γ — maximum nodes the generator can emit)
    alpha           = 0.7       (weighting of node loss vs edge loss)
    lambda_cost     = 0.05      (cost penalty coefficient in the RL reward)
    lr_cold         = 1e-4      (learning rate for cold-start training)
    lr_rl           = 1e-5      (learning rate for RL fine-tuning)
    temperature     = 1.0       (softmax temperature during generation)
    edge_threshold  = 0.5       (sigmoid threshold for edge prediction)
============================================================================
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class HeteroDesignerConfig:
    """Master configuration for the entire Hetero-Designer pipeline."""

    # ------------------------------------------------------------------
    # Semantic Encoder
    # ------------------------------------------------------------------
    # The sentence-transformer backbone used to encode queries, LLM
    # descriptions, and role descriptions into dense vectors.
    sentence_transformer_name: str = "all-MiniLM-L6-v2"

    # The backbone produces 384-dim vectors; we project them down to
    # `semantic_dim` via FFN + LayerNorm.  128 matches the paper.
    sentence_transformer_dim: int = 384
    semantic_dim: int = 128

    # Text profile that initializes the terminal-token representation.
    end_token_name: str = "EndTokenRoleController"
    end_token_description: str = (
        "You are responsible for determining whether the multi-agent system "
        "autoregressive generation process should terminate. If the current "
        "system can already provide a correct response for the given query, "
        "you trigger an immediate stop to avoid unnecessary token cost. If "
        "the system is able to provide a sufficiently correct response, you "
        "trigger an immediate stop to avoid unnecessary token usage. If the "
        "collaboration among roles remains uncertain or incomplete, you allow "
        "further generation to continue. Your role is to balance correctness "
        "and efficiency, dynamically deciding the optimal stopping point."
    )

    # ------------------------------------------------------------------
    # Binary-Star Transformer (BSFormer)
    # ------------------------------------------------------------------
    # Number of stacked BSFormer layers. Each layer updates per-satellite
    # features and both relays through cross-attention.
    bsformer_layers: int = 4

    # Number of attention heads inside every multi-head attention block.
    num_heads: int = 4

    # Dropout applied inside the BSFormer attention blocks.
    bsformer_dropout: float = 0.1

    # ------------------------------------------------------------------
    # Graph Encoder (GRU)
    # ------------------------------------------------------------------
    # Hidden dimension of the GRU that tracks the state of the
    # partially-generated DAG.  256 matches the paper.
    graph_dim: int = 256

    # ------------------------------------------------------------------
    # Autoregressive Graph Generator
    # ------------------------------------------------------------------
    # Maximum number of agent-nodes the generator can produce.
    # Generation stops when the END token is selected OR this cap
    # is reached.  6 matches the paper.
    max_agents: int = 6

    # Softmax temperature used when sampling node choices during
    # inference.  1.0 = no rescaling.
    temperature: float = 1.0

    # Sigmoid threshold for edge prediction during inference.
    # An edge is created when p(edge) >= edge_threshold.
    edge_threshold: float = 0.5

    # ------------------------------------------------------------------
    # Cold-Start Training
    # ------------------------------------------------------------------
    # Weighting between node-prediction loss and edge-prediction loss:
    #   L_cold = alpha * L_node  +  (1 - alpha) * L_edge
    alpha: float = 0.7

    # Learning rate for the supervised cold-start phase.
    lr_cold: float = 1e-4

    # Weight decay for the cold-start optimizer.
    weight_decay_cold: float = 1e-5

    # Number of cold-start training epochs.
    cold_start_epochs: int = 30

    # Batch size for cold-start training.
    cold_start_batch_size: int = 32

    # Paper training split: 2 parts cold-start, 3 parts RL.
    cold_start_data_ratio: tuple[int, int] = (2, 3)

    # Cold-start collection: four successful topologies per query, searched
    # by increasing agent count with at most four attempts at each size.
    cold_start_successes_per_query: int = 4
    cold_start_attempts_per_agent_count: int = 4

    # Paper uses lambda' in {15, 25}; use 15 by default. Executor costs in
    # this local-model pipeline are normalized token-cost proxies, so convert
    # from accumulated token units to per-thousand-token units before applying
    # lambda'. This is not an API-dollar cost.
    cold_start_cost_penalty: float = 15.0
    cold_start_cost_divisor: float = 1000.0

    # ------------------------------------------------------------------
    # Reinforcement Learning
    # ------------------------------------------------------------------
    # Reward = P(G) - lambda_cost * C(G)
    #   P(G) = 1 if the MAS answer is correct, 0 otherwise
    #   C(G) = normalised cost of executing the MAS
    lambda_cost: float = 0.05

    # Learning rate for the RL phase.
    lr_rl: float = 1e-5

    # Number of graphs sampled per query during each RL step.
    rl_samples_per_query: int = 5

    # Number of RL training epochs.
    rl_epochs: int = 10

    # Off-policy replay: sample from both successful cold-start data and the
    # historical RL trajectory buffer, grouped by query.
    rl_replay_samples_per_source: int = 2
    rl_replay_capacity: int = 2048

    # ------------------------------------------------------------------
    # LLM Pool  (System B — the actual agents)
    # ------------------------------------------------------------------
    # We use three small open-source models from different families
    # to provide genuine heterogeneity while keeping compute manageable.
    llm_names: List[str] = field(default_factory=lambda: [
        "Qwen2.5-3B-Instruct",
        "Llama-3.2-3B-Instruct",
        "Gemma-3-4B-it",
    ])

    # Human-readable model profiles used by the semantic encoder to produce
    # LLM embeddings. Keep aligned with `llm_names` and the HF IDs in
    # agents/base_llm.py. Scores below are source-reported, with differing
    # evaluation protocols; they are profile context, not a fair comparison.
    # Sources:
    # Qwen: https://arxiv.org/abs/2412.15115 (Table 9; instruction models)
    # Llama: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
    # Gemma: https://huggingface.co/google/gemma-3-4b-it
    llm_descriptions: List[str] = field(default_factory=lambda: [
        "Qwen2.5-3B-Instruct is Alibaba's 3.09-billion-parameter instruction-tuned "
        "causal language model. Qwen describes strengths in mathematics, coding, "
        "multilingual text (over 29 languages), structured data and JSON output, "
        "and instruction following. Its model card lists a 32,768-token context "
        "and generation up to 8,192 tokens. In Qwen's technical report, the "
        "3B instruction model scores 43.7 MMLU-Pro, 86.7 GSM8K, 65.9 MATH, and "
        "74.4 HumanEval. The report uses benchmark-specific prompting and metrics.",

        "Llama 3.2 3B Instruct is Meta's 3.21-billion-parameter, text-only, "
        "instruction-tuned multilingual model. Meta positions the 1B and 3B "
        "models for multilingual dialogue, agentic retrieval, summarization, "
        "and resource-constrained deployment; the model card lists eight "
        "officially supported languages and a 128K context. Meta reports for "
        "the 3B BF16 instruction model: MMLU 63.4 (5-shot), GSM8K 77.7 "
        "(8-shot CoT, em_maj1@1), and MATH 48.0 (CoT, final exact match).",

        "Gemma 3 4B IT is Google's 4-billion-parameter instruction-tuned open "
        "model, built from the research and technology used for Gemini. Gemma 3 "
        "accepts text and image input, supports more than 140 languages, and has "
        "a 128K context for the 4B size. Google's model card reports for Gemma 3 "
        "4B: MMLU 59.6 (5-shot), GSM8K 38.4 (8-shot), MATH 24.2 (4-shot), and "
        "HumanEval 36.0 (0-shot). These are source-reported evaluations, not "
        "measurements from this project.",
    ])

    # Approximate per-token costs (arbitrary normalised units).
    # Used by the RL reward to penalise expensive MAS topologies.
    llm_costs_per_token: List[float] = field(default_factory=lambda: [
        0.001,   # Qwen  — cheapest (3B)
        0.001,   # Llama — same tier (3B)
        0.0015,  # Gemma — slightly more expensive (4B)
    ])

    # ------------------------------------------------------------------
    # Role Pool
    # ------------------------------------------------------------------
    # This project uses a compact six-role subset instead of the paper's
    # 26-role experimental pool.
    num_initial_roles: int = 6

    # ------------------------------------------------------------------
    # Dataset / Evaluation
    # ------------------------------------------------------------------
    # Which benchmark to target first.
    benchmark: str = "gsm8k"

    # Random seed for reproducibility.
    seed: int = 42

    # Device to use for training/inference.
    device: str = "cuda"

# ---------------------------------------------------------------------------
# Convenience: instantiate a default config for quick imports
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = HeteroDesignerConfig()


if __name__ == "__main__":
    # Quick sanity check: print all config values
    cfg = HeteroDesignerConfig()
    print("=" * 60)
    print("Hetero-Designer — Default Configuration")
    print("=" * 60)
    for k, v in cfg.__dict__.items():
        print(f"  {k:40s} = {v}")
    print("=" * 60)
