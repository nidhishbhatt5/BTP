"""
============================================================================
Module 11 — MAS Executor
============================================================================
Executes a generated MAS DAG (a GraphSpec) by running LLM agents in
topological order.

This is the "System B" execution engine.  Hetero-Designer (System A)
generates a DAG specifying:
    - Which agents to create (LLM + Role pairs)
    - How they communicate (directed edges)

The executor:
    1. Topologically sorts the DAG.
    2. For each node in topological order:
       a. Retrieves the role's system prompt.
       b. Constructs the user prompt from the query +
          predecessor agents' outputs.
       c. Calls the appropriate LLM.
       d. Stores the output.
    3. Returns the final node(s) output as the MAS answer.
    4. Tracks total cost.

The DAG constraint ensures there are no cycles, so a topological
sort always exists.

Example:
    GraphSpec(
        nodes = [(0, 0), (1, 2), (2, 5)],
        edges = [(0, 1), (0, 2), (1, 2)]
    )

    Topological order:  node 0 → node 1 → node 2

    Execution:
        Agent 0 (Qwen/Mathematician):
            prompt = query
            → output_0

        Agent 1 (Llama/Reviewer):
            prompt = query + output_0
            → output_1

        Agent 2 (Gemma/Synthesizer):
            prompt = query + output_0 + output_1
            → output_2  (final answer)
============================================================================
"""

import sys
import os
import re
from collections import defaultdict, deque
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import GraphSpec
from agents.llm_pool import LLMPool
from roles.roles import get_role_description, get_role_names, get_role_profile


@dataclass
class ExecutionResult:
    """
    Result of executing a MAS graph on a query.

    Fields:
        final_answer:    the text output of the final agent.
        extracted_answer: the numeric answer extracted from final_answer
                          (for GSM8K evaluation).
        agent_outputs:   dict mapping node_index → agent's text output.
        total_cost:      sum of (tokens × cost_per_token) across all agents.
        total_tokens:    total input + output tokens consumed.
    """
    final_answer: str = ""
    extracted_answer: Optional[str] = None
    agent_outputs: Dict[int, str] = None
    total_cost: float = 0.0
    total_tokens: int = 0


class MASExecutor:
    """
    Executes a generated MAS DAG.

    Usage:
        executor = MASExecutor(llm_pool, config)
        result = executor.execute(graph_spec, query)
        print(result.final_answer)
        print(result.extracted_answer)
    """

    def __init__(self, llm_pool: LLMPool, config: HeteroDesignerConfig):
        self.llm_pool = llm_pool
        self.config = config

    # ------------------------------------------------------------------
    # Topological sort
    # ------------------------------------------------------------------
    @staticmethod
    def topological_sort(
        num_nodes: int,
        edges: List[Tuple[int, int]],
    ) -> List[int]:
        """
        Kahn's algorithm for topological sorting.

        Args:
            num_nodes: total number of nodes.
            edges:     list of (src, dst) directed edges.

        Returns:
            List of node indices in topological order.

        Raises:
            ValueError if the graph contains a cycle.
        """
        # Build adjacency list and in-degree count.
        adj = defaultdict(list)
        in_degree = [0] * num_nodes

        for src, dst in edges:
            adj[src].append(dst)
            in_degree[dst] += 1

        # Start with nodes that have no incoming edges.
        queue = deque()
        for i in range(num_nodes):
            if in_degree[i] == 0:
                queue.append(i)

        order = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != num_nodes:
            raise ValueError(
                f"Graph contains a cycle! "
                f"Sorted {len(order)} of {num_nodes} nodes."
            )

        return order

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    @staticmethod
    def build_agent_prompt(
        query: str,
        predecessor_outputs: List[Tuple[str, str]],
    ) -> str:
        """
        Construct the user prompt for an agent.

        Args:
            query:               the original query.
            predecessor_outputs: list of (agent_name, output_text) tuples
                                 from predecessor nodes.

        Returns:
            Formatted prompt string.
        """
        prompt_parts = [f"## Query\n{query}\n"]

        if predecessor_outputs:
            prompt_parts.append("## Previous Agent Outputs")
            for name, output in predecessor_outputs:
                prompt_parts.append(f"\n### {name}:\n{output}\n")

        prompt_parts.append(
            "\n## Your Task\n"
            "Based on the query and any previous agent outputs above, "
            "provide your analysis and answer."
        )

        return "\n".join(prompt_parts)

    # ------------------------------------------------------------------
    # Answer extraction
    # ------------------------------------------------------------------
    @staticmethod
    def extract_numeric_answer(text: str) -> Optional[str]:
        """
        Extract the numeric answer from a response.

        GSM8K convention: the final answer appears after "####".
        We also handle other common formats.

        Args:
            text: the agent's full text output.

        Returns:
            The extracted numeric answer as a string, or None if
            no answer could be extracted.
        """
        # Pattern 1: "#### <number>"  (GSM8K standard)
        match = re.search(r"####\s*(\-?[\d,]+\.?\d*)", text)
        if match:
            return match.group(1).replace(",", "")

        # Pattern 2: "the answer is <number>"
        match = re.search(
            r"[Tt]he (?:final )?answer is[:\s]+\$?(\-?[\d,]+\.?\d*)",
            text,
        )
        if match:
            return match.group(1).replace(",", "")

        # Pattern 3: last number in the text (fallback).
        numbers = re.findall(r"\-?[\d,]+\.?\d*", text)
        if numbers:
            return numbers[-1].replace(",", "")

        return None

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------
    def execute(
        self,
        graph: GraphSpec,
        query: str,
        ground_truth: Optional[str] = None,
    ) -> ExecutionResult:
        """
        Execute a MAS DAG on a query.

        Args:
            graph:        the generated GraphSpec.
            query:        the natural-language query.
            ground_truth: optional expected answer (for logging only).

        Returns:
            ExecutionResult with the MAS output.
        """
        num_nodes = graph.num_agents()
        if num_nodes == 0:
            return ExecutionResult(
                final_answer="No agents generated.",
                extracted_answer=None,
                agent_outputs={},
            )

        # --- Build adjacency structures ---
        # predecessors[i] = list of nodes with edges pointing to node i.
        predecessors = defaultdict(list)
        for src, dst in graph.edges:
            predecessors[dst].append(src)

        # --- Topological sort ---
        try:
            topo_order = self.topological_sort(num_nodes, graph.edges)
        except ValueError:
            # Cycle detected — shouldn't happen with our generator,
            # but handle gracefully.
            topo_order = list(range(num_nodes))

        # --- Execute each agent in topological order ---
        agent_outputs = {}
        total_cost = 0.0
        total_tokens = 0
        role_names = get_role_names()

        for node_idx in topo_order:
            llm_idx, role_idx = graph.nodes[node_idx]

            # Get the LLM and role.
            llm = self.llm_pool.get_llm(llm_idx)
            role_profile = get_role_profile(role_idx)
            agent_name = f"Agent-{node_idx} ({llm.get_name()}/{role_names[role_idx]})"

            # Gather predecessor outputs.
            pred_outputs = []
            for pred_idx in predecessors[node_idx]:
                pred_llm_idx, pred_role_idx = graph.nodes[pred_idx]
                pred_name = (
                    f"Agent-{pred_idx} "
                    f"({self.llm_pool.get_llm(pred_llm_idx).get_name()}"
                    f"/{role_names[pred_role_idx]})"
                )
                pred_outputs.append((pred_name, agent_outputs[pred_idx]))

            # Build the prompt.
            user_prompt = self.build_agent_prompt(query, pred_outputs)
            user_prompt = (
                "## Role Profile\n"
                f"Name: {role_profile['Name']}\n"
                f"MessageAggregation: {role_profile['MessageAggregation']}\n"
                f"Description: {get_role_description(role_idx)}\n"
                f"OutputFormat: {role_profile['OutputFormat']}\n"
                f"PostProcess: {role_profile['PostProcess']}\n"
                f"PostDescription: {role_profile['PostDescription']}\n"
                f"PostOutputFormat: {role_profile['PostOutputFormat']}\n\n"
                + user_prompt
            )

            # Call the LLM.
            response = llm.generate(
                prompt=user_prompt,
                max_tokens=512,
            )

            agent_outputs[node_idx] = response

            # Estimate tokens (rough: 1 token ≈ 4 characters).
            input_tokens = len(user_prompt) // 4
            output_tokens = len(response) // 4
            cost = (input_tokens + output_tokens) * llm.get_cost_per_token()

            total_cost += cost
            total_tokens += input_tokens + output_tokens

        # --- Get the final answer ---
        # The final answer comes from the last node in topological order.
        final_node_idx = topo_order[-1]
        final_answer = agent_outputs[final_node_idx]
        extracted = self.extract_numeric_answer(final_answer)

        return ExecutionResult(
            final_answer=final_answer,
            extracted_answer=extracted,
            agent_outputs=agent_outputs,
            total_cost=total_cost,
            total_tokens=total_tokens,
        )


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("MAS Executor — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    pool = LLMPool.from_config(cfg, use_mock=True)
    executor = MASExecutor(pool, cfg)

    # Create a sample graph:
    #   Agent 0: Qwen/Mathematician
    #   Agent 1: Llama/Reviewer
    #   Agent 2: Gemma/Synthesizer
    #   Edges: 0→1, 0→2, 1→2
    graph = GraphSpec(
        nodes=[(0, 0), (1, 2), (2, 5)],
        edges=[(0, 1), (0, 2), (1, 2)],
    )

    query = "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast."

    print(f"\n  Graph: {graph}")
    print(f"  Query: {query[:60]}…")

    # Execute.
    result = executor.execute(graph, query)

    print(f"\n  Final answer (raw):   {result.final_answer[:120]}…")
    print(f"  Extracted answer:     {result.extracted_answer}")
    print(f"  Total cost:           {result.total_cost:.4f}")
    print(f"  Total tokens:         {result.total_tokens}")
    print(f"  Agent outputs:        {len(result.agent_outputs)} agents")

    # Show each agent's output.
    for idx, output in result.agent_outputs.items():
        llm_i, role_i = graph.nodes[idx]
        print(f"\n    Agent {idx} ({pool.get_llm(llm_i).get_name()}):")
        print(f"      {output[:100]}…")

    print("\n  ✓ Executor ran successfully.")
    print("=" * 60)
