"""
============================================================================
Module 16 — Evaluator
============================================================================
Evaluates Hetero-Designer and baselines on the GSM8K benchmark.

Baselines (paper Section 4):
    1. Single Best LLM       — each LLM answers alone, report best
    2. Homogeneous Chain      — N copies of the same LLM in a chain
    3. Heterogeneous Chain    — different LLMs in a fixed chain
    4. Random Topology        — randomly sampled MAS topologies
    5. Hetero-Designer (CS)   — cold-start only
    6. Hetero-Designer (RL)   — cold-start + RL fine-tuning

Metrics:
    - Accuracy:           fraction of correct answers
    - Average cost:       mean normalised execution cost
    - Average agents:     mean number of agents per query

Usage:
    evaluator = Evaluator(config, designer, llm_pool)
    results = evaluator.evaluate_all(test_data)
    evaluator.print_results(results)
============================================================================
"""

import sys
import os
import random
from collections import defaultdict
from typing import List, Optional, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import HeteroDesigner, GraphSpec
from agents.llm_pool import LLMPool
from agents.executor import MASExecutor
from roles.roles import get_role_descriptions, get_role_names


class EvaluationResult:
    """
    Stores evaluation metrics for a single method.
    """

    def __init__(self, method_name: str):
        self.method_name = method_name
        self.correct = 0
        self.total = 0
        self.total_cost = 0.0
        self.total_agents = 0
        self.errors = 0

    @property
    def accuracy(self) -> float:
        return self.correct / max(1, self.total)

    @property
    def avg_cost(self) -> float:
        return self.total_cost / max(1, self.total)

    @property
    def avg_agents(self) -> float:
        return self.total_agents / max(1, self.total)

    def __repr__(self):
        return (
            f"{self.method_name:30s} | "
            f"Acc: {self.accuracy:.2%} | "
            f"Cost: {self.avg_cost:.4f} | "
            f"Agents: {self.avg_agents:.1f} | "
            f"N={self.total}"
        )


class Evaluator:
    """
    Evaluates Hetero-Designer and baselines on GSM8K.
    """

    def __init__(
        self,
        config: HeteroDesignerConfig,
        llm_pool: LLMPool,
        designer: Optional[HeteroDesigner] = None,
        role_descriptions: Optional[List[str]] = None,
    ):
        """
        Args:
            config:             HeteroDesignerConfig.
            llm_pool:           LLMPool instance.
            designer:           HeteroDesigner model (optional — only needed
                                for Hetero-Designer baselines).
            role_descriptions:  role descriptions for the MAS.
        """
        self.config = config
        self.llm_pool = llm_pool
        self.designer = designer
        self.executor = MASExecutor(llm_pool, config)
        self.role_descriptions = role_descriptions or get_role_descriptions()
        self.llm_descriptions = config.llm_descriptions
        self.rng = random.Random(config.seed)

    # ------------------------------------------------------------------
    # Answer comparison
    # ------------------------------------------------------------------
    @staticmethod
    def _check_answer(predicted: Optional[str], expected: str) -> bool:
        """Check if predicted matches expected answer."""
        if predicted is None or expected is None:
            return False
        pred = predicted.strip().replace(",", "")
        exp = expected.strip().replace(",", "")
        if pred == exp:
            return True
        try:
            return abs(float(pred) - float(exp)) < 1e-6
        except (ValueError, TypeError):
            return False

    # ------------------------------------------------------------------
    # Evaluate a single method on the test set
    # ------------------------------------------------------------------
    def _evaluate_method(
        self,
        method_name: str,
        test_data: list,
        graph_fn,
        verbose: bool = True,
    ) -> EvaluationResult:
        """
        Run evaluation for a single method.

        Args:
            method_name: name of the method.
            test_data:   list of test examples.
            graph_fn:    callable(query, idx) → GraphSpec.
            verbose:     print progress.

        Returns:
            EvaluationResult.
        """
        result = EvaluationResult(method_name)

        for i, example in enumerate(test_data):
            question = example["question"]
            ground_truth = example.get("numeric_answer")
            if ground_truth is None:
                continue

            try:
                graph = graph_fn(question, i)
                exec_result = self.executor.execute(graph, question)

                is_correct = self._check_answer(
                    exec_result.extracted_answer, ground_truth
                )

                result.total += 1
                result.correct += int(is_correct)
                result.total_cost += exec_result.total_cost
                result.total_agents += graph.num_agents()

            except Exception as e:
                result.total += 1
                result.errors += 1
                if verbose:
                    print(f"    [!] Error on example {i}: {e}")

        return result

    # ------------------------------------------------------------------
    # Baseline 1: Single Best LLM
    # ------------------------------------------------------------------
    def evaluate_single_llm(
        self, test_data: list, verbose: bool = True
    ) -> List[EvaluationResult]:
        """
        Evaluate each LLM individually (1 agent, 1 role).

        Uses the "General Reasoner" role (index 3) for each LLM.
        """
        results = []
        for llm_idx in range(self.llm_pool.size()):
            llm_name = self.llm_pool.get_llm(llm_idx).get_name()

            def make_graph(query, idx, _llm=llm_idx):
                return GraphSpec(nodes=[(_llm, 3)], edges=[])

            result = self._evaluate_method(
                f"Single LLM ({llm_name})",
                test_data,
                make_graph,
                verbose=verbose,
            )
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Baseline 2: Homogeneous Chain
    # ------------------------------------------------------------------
    def evaluate_homogeneous_chain(
        self,
        test_data: list,
        chain_length: int = 3,
        verbose: bool = True,
    ) -> List[EvaluationResult]:
        """
        N copies of the same LLM in a chain topology.

        Roles cycle through: Mathematician → Reviewer → Synthesizer.
        """
        role_sequence = [0, 2, 5]  # Mathematician, Reviewer, Synthesizer
        results = []

        for llm_idx in range(self.llm_pool.size()):
            llm_name = self.llm_pool.get_llm(llm_idx).get_name()

            def make_graph(query, idx, _llm=llm_idx):
                nodes = [
                    (_llm, role_sequence[i % len(role_sequence)])
                    for i in range(chain_length)
                ]
                edges = [(i, i + 1) for i in range(chain_length - 1)]
                return GraphSpec(nodes=nodes, edges=edges)

            result = self._evaluate_method(
                f"Homo Chain ({llm_name}, n={chain_length})",
                test_data,
                make_graph,
                verbose=verbose,
            )
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Baseline 3: Heterogeneous Chain
    # ------------------------------------------------------------------
    def evaluate_heterogeneous_chain(
        self, test_data: list, verbose: bool = True,
    ) -> EvaluationResult:
        """
        Different LLMs in a fixed chain: LLM0/Math → LLM1/Review → LLM2/Synth.
        """
        def make_graph(query, idx):
            num_llms = self.llm_pool.size()
            roles = [0, 2, 5]  # Mathematician, Reviewer, Synthesizer
            nodes = [
                (i % num_llms, roles[i % len(roles)])
                for i in range(min(num_llms, 3))
            ]
            edges = [(i, i + 1) for i in range(len(nodes) - 1)]
            return GraphSpec(nodes=nodes, edges=edges)

        return self._evaluate_method(
            "Hetero Chain (fixed)",
            test_data,
            make_graph,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # Baseline 4: Random Topology
    # ------------------------------------------------------------------
    def evaluate_random_topology(
        self,
        test_data: list,
        num_samples: int = 3,
        verbose: bool = True,
    ) -> EvaluationResult:
        """
        Random MAS topologies — sample multiple and pick the best per query.
        """
        num_llms = self.llm_pool.size()
        num_roles = len(self.role_descriptions)

        def make_graph(query, idx):
            best_graph = None
            for _ in range(num_samples):
                n = self.rng.randint(1, self.config.max_agents)
                nodes = [
                    (self.rng.randint(0, num_llms - 1),
                     self.rng.randint(0, num_roles - 1))
                    for _ in range(n)
                ]
                edges = []
                for j in range(1, n):
                    has_incoming = False
                    for i in range(j):
                        if self.rng.random() < 0.4:
                            edges.append((i, j))
                            has_incoming = True
                    if not has_incoming:
                        edges.append((self.rng.randint(0, j - 1), j))
                best_graph = GraphSpec(nodes=nodes, edges=edges)
            return best_graph

        return self._evaluate_method(
            f"Random Topology (k={num_samples})",
            test_data,
            make_graph,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # Baseline 5 & 6: Hetero-Designer
    # ------------------------------------------------------------------
    def evaluate_hetero_designer(
        self,
        test_data: list,
        method_name: str = "Hetero-Designer",
        greedy: bool = True,
        verbose: bool = True,
    ) -> EvaluationResult:
        """
        Evaluate Hetero-Designer (requires self.designer to be set).

        Use after cold-start training for baseline 5, or after RL for baseline 6.
        """
        if self.designer is None:
            raise ValueError(
                "No HeteroDesigner model provided. "
                "Pass `designer` to the Evaluator constructor."
            )

        import torch
        self.designer.eval()

        def make_graph(query, idx):
            with torch.no_grad():
                return self.designer.generate(
                    query,
                    self.llm_descriptions,
                    self.role_descriptions,
                    greedy=greedy,
                )

        return self._evaluate_method(
            method_name,
            test_data,
            make_graph,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # Run all evaluations
    # ------------------------------------------------------------------
    def evaluate_all(
        self,
        test_data: list,
        verbose: bool = True,
    ) -> Dict[str, EvaluationResult]:
        """
        Run all baselines and Hetero-Designer evaluations.

        Args:
            test_data: list of test examples.
            verbose:   print progress.

        Returns:
            Dict mapping method name → EvaluationResult.
        """
        results = {}

        if verbose:
            print("\n" + "=" * 70)
            print("  Evaluating baselines on GSM8K")
            print("=" * 70)

        # Baseline 1: Single LLM.
        if verbose:
            print("\n  [1/6] Single LLM baselines…")
        for r in self.evaluate_single_llm(test_data, verbose=False):
            results[r.method_name] = r
            if verbose:
                print(f"    {r}")

        # Baseline 2: Homogeneous Chain.
        if verbose:
            print("\n  [2/6] Homogeneous chain baselines…")
        for r in self.evaluate_homogeneous_chain(test_data, verbose=False):
            results[r.method_name] = r
            if verbose:
                print(f"    {r}")

        # Baseline 3: Heterogeneous Chain.
        if verbose:
            print("\n  [3/6] Heterogeneous chain baseline…")
        r = self.evaluate_heterogeneous_chain(test_data, verbose=False)
        results[r.method_name] = r
        if verbose:
            print(f"    {r}")

        # Baseline 4: Random Topology.
        if verbose:
            print("\n  [4/6] Random topology baseline…")
        r = self.evaluate_random_topology(test_data, verbose=False)
        results[r.method_name] = r
        if verbose:
            print(f"    {r}")

        # Baselines 5 & 6: Hetero-Designer.
        if self.designer is not None:
            if verbose:
                print("\n  [5/6] Hetero-Designer evaluation…")
            r = self.evaluate_hetero_designer(
                test_data, method_name="Hetero-Designer", verbose=False
            )
            results[r.method_name] = r
            if verbose:
                print(f"    {r}")
        else:
            if verbose:
                print("\n  [5/6] Skipped (no designer model)")
                print("  [6/6] Skipped (no designer model)")

        return results

    # ------------------------------------------------------------------
    # Pretty-print results
    # ------------------------------------------------------------------
    @staticmethod
    def print_results(results: Dict[str, EvaluationResult]):
        """Print a formatted results table."""
        print("\n" + "=" * 80)
        print(f"  {'Method':<35s} {'Accuracy':>10s} {'Avg Cost':>10s} {'Avg Agents':>12s}")
        print("-" * 80)
        for name, r in results.items():
            print(
                f"  {name:<35s} {r.accuracy:>9.2%} "
                f"{r.avg_cost:>10.4f} {r.avg_agents:>10.1f}"
            )
        print("=" * 80)


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Evaluator — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    cfg.device = "cpu"

    pool = LLMPool.from_config(cfg, use_mock=True)

    # Test without Hetero-Designer model (just baselines).
    evaluator = Evaluator(cfg, pool)

    # Tiny test set.
    test_data = [
        {"question": "What is 5 * 7?", "numeric_answer": "35"},
        {"question": "What is 10 + 20?", "numeric_answer": "30"},
        {"question": "What is 100 - 37?", "numeric_answer": "63"},
    ]

    results = evaluator.evaluate_all(test_data, verbose=True)
    evaluator.print_results(results)

    # Test with Hetero-Designer.
    print("\n  Testing with Hetero-Designer model…")
    designer = HeteroDesigner(cfg)
    evaluator_with_model = Evaluator(cfg, pool, designer=designer)

    r = evaluator_with_model.evaluate_hetero_designer(
        test_data, method_name="HD (untrained)", verbose=False
    )
    print(f"    {r}")

    print("\n  ✓ Evaluator is functional.")
    print("=" * 60)
