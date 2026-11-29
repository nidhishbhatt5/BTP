"""
============================================================================
Module 13 — Cold-Start Dataset Generator
============================================================================
Generates supervised training data for the cold-start phase of
Hetero-Designer (paper Section 3.4).

Process (paper Appendix B.3):
    1. For each query, try agent counts from one through max_agents.
    2. Sample at most four random topologies for each exact agent count.
    3. Stop after collecting four successful graphs or exhausting all sizes.

The generated dataset consists of (query, GraphSpec) pairs that the
ColdStartTrainer uses for teacher-forced training.

Random topology candidates vary their LLM/role assignments and edges.

Usage:
    generator = ColdStartGenerator(config, llm_pool)
    dataset = generator.generate(train_data, max_queries=100)
    # dataset is a list of ColdStartExample
============================================================================
"""

import sys
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import GraphSpec
from agents.llm_pool import LLMPool
from agents.executor import MASExecutor


@dataclass
class ColdStartExample:
    """
    A single training example for cold-start supervised learning.

    Fields:
        query:           the natural-language question.
        graph:           the successful MAS topology (GraphSpec).
        ground_truth:    the expected numeric answer.
        predicted_answer: what the MAS actually produced.
        cost:            execution cost of this topology.
    """
    query: str
    graph: GraphSpec
    ground_truth: str
    predicted_answer: str
    cost: float


class ColdStartGenerator:
    """
    Generates cold-start data with size-stratified random sampling,
    retaining successful topologies as supervised examples.
    """

    def __init__(
        self,
        config: HeteroDesignerConfig,
        llm_pool: LLMPool,
    ):
        self.config = config
        self.llm_pool = llm_pool
        self.executor = MASExecutor(llm_pool, config)
        self.rng = random.Random(config.seed)

        # Pool sizes.
        self.num_llms = llm_pool.size()
        self.num_roles = config.num_initial_roles

    # ------------------------------------------------------------------
    # Random DAG sampling
    # ------------------------------------------------------------------
    def _sample_random_graph(self, num_agents: Optional[int] = None) -> GraphSpec:
        """
        Sample a random MAS DAG.

        Random choices:
            - Number of agents: uniform in [1, max_agents]
            - Each agent: random (LLM, Role) pair
            - Edges: for each pair (i, j) with i < j, include edge
              i→j with probability 0.4.  If a node has no incoming
              edges (except the first), add at least one random
              predecessor to ensure connectivity.

        The sequential ordering guarantees the result is a DAG.
        """
        if num_agents is None:
            num_agents = self.rng.randint(1, self.config.max_agents)

        # Sample (LLM, Role) pairs.
        nodes = []
        for _ in range(num_agents):
            llm_idx = self.rng.randint(0, self.num_llms - 1)
            role_idx = self.rng.randint(0, self.num_roles - 1)
            nodes.append((llm_idx, role_idx))

        # Sample edges (only forward: i → j where i < j).
        edges = []
        for j in range(1, num_agents):
            has_incoming = False
            for i in range(j):
                if self.rng.random() < 0.4:
                    edges.append((i, j))
                    has_incoming = True

            # Ensure at least one predecessor for connectivity.
            if not has_incoming:
                pred = self.rng.randint(0, j - 1)
                edges.append((pred, j))

        return GraphSpec(nodes=nodes, edges=edges)

    # ------------------------------------------------------------------
    # Answer comparison
    # ------------------------------------------------------------------
    @staticmethod
    def _answers_match(predicted: Optional[str], expected: str) -> bool:
        """
        Check if the predicted answer matches the expected answer.

        Handles:
            - None predictions (always False)
            - Whitespace/comma differences
            - Integer vs float equivalence (e.g. "42.0" == "42")
        """
        if predicted is None or expected is None:
            return False

        # Clean both answers.
        pred = predicted.strip().replace(",", "")
        exp = expected.strip().replace(",", "")

        # Direct string match.
        if pred == exp:
            return True

        # Try numeric comparison.
        try:
            return abs(float(pred) - float(exp)) < 1e-6
        except (ValueError, TypeError):
            return False

    # ------------------------------------------------------------------
    # Main generation method
    # ------------------------------------------------------------------
    def generate(
        self,
        train_data: list,
        max_queries: Optional[int] = None,
        candidates_per_query: Optional[int] = None,
        keep_per_query: Optional[int] = None,
        verbose: bool = True,
        *,
        attempts_per_agent_count: Optional[int] = None,
        successes_per_query: Optional[int] = None,
    ) -> List[ColdStartExample]:
        """
        Generate the cold-start dataset.

        Args:
            train_data:           list of dicts with keys
                                  "question", "numeric_answer".
            max_queries:          how many queries to process
                                  (default: all).
            candidates_per_query: legacy alias for attempts_per_agent_count.
            keep_per_query:       legacy alias for successes_per_query.
            attempts_per_agent_count: random topologies tried at each graph
                                      size (default four, per the paper).
            successes_per_query:  successful graphs retained per query
                                  (default four, per the paper).
            verbose:              print progress.

        Returns:
            List of ColdStartExample.
        """
        if attempts_per_agent_count is None:
            attempts_per_agent_count = (
                candidates_per_query
                if candidates_per_query is not None
                else self.config.cold_start_attempts_per_agent_count
            )
        if successes_per_query is None:
            successes_per_query = (
                keep_per_query
                if keep_per_query is not None
                else self.config.cold_start_successes_per_query
            )
        if attempts_per_agent_count < 1 or successes_per_query < 1:
            raise ValueError("Cold-start attempt and success limits must be positive")

        queries = train_data
        if max_queries is not None:
            queries = queries[:max_queries]

        dataset = []
        total_tried = 0
        total_success = 0

        for q_idx, example in enumerate(queries):
            question = example["question"]
            ground_truth = example["numeric_answer"]

            if ground_truth is None:
                continue

            successes_for_query = []

            # Search small systems first, trying at most four random
            # topologies for each exact agent count.
            for num_agents in range(1, self.config.max_agents + 1):
                for _ in range(attempts_per_agent_count):
                    if len(successes_for_query) >= successes_per_query:
                        break
                    total_tried += 1

                    graph = self._sample_random_graph(num_agents)
                    try:
                        result = self.executor.execute(
                            graph, question, ground_truth=ground_truth
                        )
                    except Exception as e:
                        if verbose:
                            print(f"    [!] Execution error: {e}")
                        continue

                    if self._answers_match(result.extracted_answer, ground_truth):
                        successes_for_query.append(ColdStartExample(
                            query=question,
                            graph=graph,
                            ground_truth=ground_truth,
                            predicted_answer=result.extracted_answer,
                            cost=result.total_cost,
                        ))
                        total_success += 1

                if len(successes_for_query) >= successes_per_query:
                    break

            dataset.extend(successes_for_query)

            if verbose and (q_idx + 1) % 10 == 0:
                print(
                    f"  [ColdStartGenerator] Processed {q_idx + 1}/{len(queries)} "
                    f"queries | {total_success}/{total_tried} successful "
                    f"({100 * total_success / max(1, total_tried):.1f}%)"
                )

        if verbose:
            print(
                f"\n  [ColdStartGenerator] Done. "
                f"{len(dataset)} examples from {len(queries)} queries. "
                f"Success rate: {100 * total_success / max(1, total_tried):.1f}%"
            )

        return dataset


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Cold-Start Generator — smoke test")
    print("=" * 60)

    from data.gsm8k_loader import GSM8KLoader

    cfg = HeteroDesignerConfig()
    pool = LLMPool.from_config(cfg, use_mock=True)
    loader = GSM8KLoader(cfg)

    # Use a small subset for the smoke test.
    train = loader.get_train(max_samples=5)

    generator = ColdStartGenerator(cfg, pool)
    dataset = generator.generate(
        train,
        attempts_per_agent_count=4,
        successes_per_query=4,
        verbose=True,
    )

    print(f"\n  Generated {len(dataset)} cold-start examples.")

    for i, ex in enumerate(dataset[:3]):
        print(f"\n  Example {i}:")
        print(f"    Q: {ex.query[:80]}…")
        print(f"    Graph: {ex.graph}")
        print(f"    Expected: {ex.ground_truth}")
        print(f"    Got:      {ex.predicted_answer}")
        print(f"    Cost:     {ex.cost:.4f}")

    print("\n  ✓ Cold-start generator is ready.")
    print("=" * 60)
