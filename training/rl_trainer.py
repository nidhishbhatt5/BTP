"""
============================================================================
Module 15 — Reinforcement Learning Trainer
============================================================================
    Fine-tunes Hetero-Designer on D_RL with cost-aware Monte Carlo advantages
    and off-policy replay from D_cold and a historical trajectory buffer.

Reward function:
    R(G) = P(G) - λ · C(G)

    P(G) = 1 if the MAS answer is correct, 0 otherwise
    C(G) = normalised execution cost
    λ = 0.05 (cost penalty coefficient)

    Training algorithm (paper Eq. 11):
    For K graphs sampled for a query, A_k is the normalized success share
    minus the normalized cost share. Stored trajectories are teacher-forced
    again under the current policy before replay updates.

    For each query q:
        1. Sample K graphs:  G_1, …, G_K  ~  π_θ(·|q)
        2. Execute each graph and compute reward R(G_k)
          3. Compute A_k as normalized success share minus normalized cost share.
          4. Update current trajectories and replay trajectories after recomputing
              their action probabilities under the current policy.

    The log-probability of a graph is the sum of log-probabilities
    of all node and edge decisions during generation.

Why RL after cold-start?
    Cold-start training teaches the model to imitate successful
    topologies, but it doesn't optimise for the actual task reward.
    RL fine-tuning lets the model discover novel topologies that
    are better than anything in the cold-start dataset.

Usage:
    rl_trainer = RLTrainer(config, designer, llm_pool)
    rl_trainer.train(train_data, epochs=10)
============================================================================
"""

import sys
import os
import time
import random
from collections import defaultdict
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.hetero_designer import HeteroDesigner, GraphSpec
from agents.llm_pool import LLMPool
from agents.executor import MASExecutor
from roles.roles import get_role_descriptions


class RLTrainer:
    """
    REINFORCE trainer for Hetero-Designer.

    Fine-tunes the model after cold-start to maximise task reward
    while penalising high-cost topologies.
    """

    def __init__(
        self,
        config: HeteroDesignerConfig,
        designer: HeteroDesigner,
        llm_pool: LLMPool,
        role_descriptions: Optional[List[str]] = None,
    ):
        """
        Args:
            config:             HeteroDesignerConfig.
            designer:           HeteroDesigner model (should be pre-trained
                                with cold-start).
            llm_pool:           LLMPool for executing generated graphs.
            role_descriptions:  list of R role descriptions.
        """
        self.config = config
        self.designer = designer
        self.llm_pool = llm_pool
        self.executor = MASExecutor(llm_pool, config)
        self.role_descriptions = role_descriptions or get_role_descriptions()
        self.llm_descriptions = config.llm_descriptions

        # Device.
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )
        self.designer = self.designer.to(self.device)

        # RL-specific optimizer (lower learning rate than cold-start).
        trainable_params = [
            p for p in self.designer.parameters() if p.requires_grad
        ]
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=config.lr_rl,
        )

        self._rng = random.Random(config.seed)
        self._replay_buffer: list[dict] = []

    # ------------------------------------------------------------------
    # Generate a graph WITH log-probabilities (for policy gradient)
    # ------------------------------------------------------------------
    def _generate_with_log_prob(
        self,
        query_text: str,
    ) -> Tuple[GraphSpec, torch.Tensor]:
        """
        Generate a graph and compute the log-probability of the
        generation trajectory.

        Unlike HeteroDesigner.generate() which uses @torch.no_grad(),
        this method keeps gradients alive for REINFORCE.

        Args:
            query_text: the query.

        Returns:
            (graph, log_prob) where log_prob is a scalar tensor with
            gradient information.
        """
        self.designer.train()

        M = len(self.llm_descriptions)
        R = len(self.role_descriptions)
        END_IDX = M * R

        # Encode (shared computation).
        llm_features, role_features, end_feature, query_context = self.designer._encode(
            query_text, self.llm_descriptions, self.role_descriptions
        )

        root_state = self.designer.graph_encoder.get_initial_state(
            batch_size=1, query_context=query_context
        )
        graph_node_states = [root_state.squeeze(0)]
        node_depths = [0]
        graph = GraphSpec()
        node_log_probs = []
        edge_log_probs = []

        for step in range(self.config.max_agents):
            node_states = torch.stack(graph_node_states, dim=0).unsqueeze(0)
            graph_context = self.designer.graph_encoder.graph_embedding(
                node_states, query_context
            )
            # Node prediction.
            node_logits = self.designer.node_predictor(
                graph_context, llm_features, role_features, end_feature
            )
            # Apply temperature.
            scaled_logits = node_logits / self.config.temperature

            # Sample from the distribution.
            node_probs = F.softmax(scaled_logits, dim=-1)
            dist = torch.distributions.Categorical(node_probs)
            chosen_idx = dist.sample()
            node_log_prob = dist.log_prob(chosen_idx).reshape(())
            node_log_probs.append(node_log_prob)

            chosen_val = chosen_idx.item()

            # Check for END.
            if chosen_val == END_IDX:
                break

            # Decode (LLM, Role).
            llm_idx = chosen_val // R
            role_idx = chosen_val % R
            graph.nodes.append((llm_idx, role_idx))

            # Build node embedding.
            llm_feat = llm_features[:, llm_idx, :]
            role_feat = role_features[:, role_idx, :]
            node_emb = self.designer.graph_encoder.make_node_embedding(
                llm_feat, role_feat
            )

            # Edge prediction.
            if len(graph_node_states) > 1:
                existing_embs = torch.stack(
                    graph_node_states[1:], dim=0
                ).unsqueeze(0)

                edge_logits = self.designer.edge_predictor(
                    existing_embs, node_emb, graph_context
                )
                # edge_logits: [1, T]

                edge_probs = torch.sigmoid(edge_logits)
                # Sample edges using Bernoulli.
                edge_dist = torch.distributions.Bernoulli(edge_probs)
                edge_samples = edge_dist.sample()
                edge_log_prob = edge_dist.log_prob(edge_samples).sum().reshape(())
                edge_log_probs.append(edge_log_prob)

                new_node_idx = len(graph.nodes) - 1
                for src_idx in range(edge_samples.size(1)):
                    if edge_samples[0, src_idx].item() > 0.5:
                        graph.edges.append((src_idx, new_node_idx))

            # Predecessor aggregation.
            pred_indices = [
                src for (src, dst) in graph.edges
                if dst == len(graph.nodes) - 1
            ]
            if pred_indices:
                pred_embs = torch.stack(
                    [graph_node_states[i + 1] for i in pred_indices]
                ).unsqueeze(0)
            else:
                pred_embs = None

            depth, rank = self.designer.graph_encoder.node_position(
                pred_indices, node_depths
            )
            node_state = self.designer.graph_encoder.step(
                node_emb, pred_embs, depth=depth, rank=rank
            )
            graph_node_states.append(node_state.squeeze(0))
            node_depths.append(depth)

        # Total log-probability of the trajectory.
        node_log_prob_sum = (
            torch.stack(node_log_probs).sum()
            if node_log_probs else torch.tensor(0.0, device=self.device)
        )
        edge_log_prob_sum = (
            torch.stack(edge_log_probs).sum()
            if edge_log_probs else torch.tensor(0.0, device=self.device)
        )
        total_log_prob = (
            self.config.alpha * node_log_prob_sum
            + (1.0 - self.config.alpha) * edge_log_prob_sum
        )

        return graph, total_log_prob

    # ------------------------------------------------------------------
    # Compute reward
    # ------------------------------------------------------------------
    def _compute_reward(
        self,
        graph: GraphSpec,
        query: str,
        ground_truth: str,
    ) -> Tuple[float, float, bool]:
        """
        Execute the graph and compute the RL reward.

        R(G) = P(G) - λ · C(G)

        Args:
            graph:        generated GraphSpec.
            query:        the query string.
            ground_truth: expected numeric answer.

        Returns:
            (reward, cost, is_correct)
        """
        result = self.executor.execute(graph, query)

        # Check correctness.
        is_correct = False
        if result.extracted_answer is not None:
            pred = result.extracted_answer.strip().replace(",", "")
            exp = ground_truth.strip().replace(",", "")
            try:
                is_correct = abs(float(pred) - float(exp)) < 1e-6
            except (ValueError, TypeError):
                is_correct = (pred == exp)

        P = 1.0 if is_correct else 0.0
        C = result.total_cost

        # Normalise cost.  Use a simple scaling: divide by a reasonable
        # upper bound so C ∈ [0, 1] approximately.
        max_cost = (
            self.config.max_agents * 512 *
            max(self.config.llm_costs_per_token) * 2
        )
        C_norm = min(C / max(max_cost, 1e-8), 1.0)

        reward = P - self.config.lambda_cost * C_norm
        return reward, C, is_correct

    def _trajectory_log_prob(self, query: str, graph: GraphSpec) -> torch.Tensor:
        """Re-evaluate a stored trajectory under the current policy."""
        output = self.designer(
            query,
            self.llm_descriptions,
            self.role_descriptions,
            graph,
        )
        node_log_prob = torch.stack([
            F.log_softmax(logits, dim=-1).gather(1, target.view(-1, 1)).sum()
            for logits, target in zip(
                output.node_logits_list, output.node_targets_list
            )
        ]).sum()
        if output.edge_logits_list:
            edge_log_prob = -torch.stack([
                F.binary_cross_entropy_with_logits(
                    logits, target, reduction="sum"
                )
                for logits, target in zip(
                    output.edge_logits_list, output.edge_targets_list
                )
            ]).sum()
        else:
            edge_log_prob = node_log_prob.new_zeros(())
        return (
            self.config.alpha * node_log_prob
            + (1.0 - self.config.alpha) * edge_log_prob
        )

    @staticmethod
    def _cost_aware_advantages(records: list[dict]) -> torch.Tensor:
        """Empirical-Bayes success-share minus cost-share advantages."""
        successes = torch.tensor(
            [float(record["correct"]) for record in records], dtype=torch.float32
        )
        costs = torch.tensor(
            [max(0.0, float(record["cost"])) for record in records],
            dtype=torch.float32,
        )
        success_share = successes / successes.sum().clamp_min(1.0)
        cost_share = costs / costs.sum().clamp_min(1e-8)
        return success_share - cost_share

    def _replay_policy_update(self, cold_start_data: list) -> float:
        """Sample same-query trajectories from D_cold and D_replay."""
        cold_groups = defaultdict(list)
        for example in cold_start_data:
            cold_groups[example.query].append({
                "query": example.query,
                "graph": example.graph,
                "correct": True,
                "cost": example.cost,
            })

        historical_groups = defaultdict(list)
        for record in self._replay_buffer:
            historical_groups[record["query"]].append(record)

        replay_sources = (cold_groups, historical_groups)
        replay_losses = []
        sample_count = self.config.rl_replay_samples_per_source
        if sample_count < 2:
            raise ValueError("rl_replay_samples_per_source must be at least two")

        for groups in replay_sources:
            eligible_queries = [
                query for query, records in groups.items()
                if len(records) >= 2
            ]
            if not eligible_queries:
                continue
            query = self._rng.choice(eligible_queries)
            records = self._rng.sample(
                groups[query], min(sample_count, len(groups[query]))
            )
            advantages = self._cost_aware_advantages(records).to(self.device)
            log_probs = torch.stack([
                self._trajectory_log_prob(record["query"], record["graph"])
                for record in records
            ])
            replay_losses.append(-(advantages * log_probs).mean())

        if not replay_losses:
            return 0.0

        replay_loss = torch.stack(replay_losses).mean()
        self.optimizer.zero_grad(set_to_none=True)
        replay_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.designer.parameters(), max_norm=1.0)
        self.optimizer.step()
        return float(replay_loss.detach().item())

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(
        self,
        train_data: list,
        epochs: Optional[int] = None,
        samples_per_query: Optional[int] = None,
        max_queries_per_epoch: Optional[int] = None,
        save_path: Optional[str] = None,
        cold_start_data: Optional[list] = None,
        verbose: bool = True,
    ) -> dict:
        """
        Run the REINFORCE training loop.

        Args:
            train_data:             list of dicts with keys
                                    "question", "numeric_answer".
            epochs:                 number of RL epochs (default from config).
            samples_per_query:      graphs sampled per query per epoch
                                    (default from config).
            max_queries_per_epoch:  limit queries per epoch (for speed).
            save_path:              directory for checkpoints.
            cold_start_data:        successful trajectories in D_cold for
                                    paper-style off-policy replay.
            verbose:                print progress.

        Returns:
            dict with training statistics.
        """
        if epochs is None:
            epochs = self.config.rl_epochs
        if samples_per_query is None:
            samples_per_query = self.config.rl_samples_per_query

        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)

        stats = {
            "epoch_rewards": [],
            "epoch_accuracy": [],
            "epoch_costs": [],
            "replay_losses": [],
        }
        cold_start_data = cold_start_data or []

        for epoch in range(epochs):
            epoch_start = time.time()
            epoch_rewards = []
            epoch_correct = 0
            epoch_total = 0
            epoch_costs = []

            queries = train_data
            if max_queries_per_epoch is not None:
                queries = queries[:max_queries_per_epoch]

            for q_idx, example in enumerate(queries):
                question = example["question"]
                ground_truth = example.get("numeric_answer")
                if ground_truth is None:
                    continue

                query_log_probs = []
                query_costs = []
                query_correct = []
                pending_replay_records = []

                for _ in range(samples_per_query):
                    # Sample a graph with gradient tracking.
                    graph, log_prob = self._generate_with_log_prob(question)

                    # Compute reward.
                    reward, cost, correct = self._compute_reward(
                        graph, question, ground_truth
                    )

                    query_log_probs.append(log_prob)
                    query_costs.append(cost)
                    query_correct.append(correct)
                    pending_replay_records.append({
                        "query": question,
                        "graph": graph,
                        "correct": bool(correct),
                        "cost": float(cost),
                    })
                    epoch_rewards.append(reward)
                    epoch_costs.append(cost)
                    epoch_total += 1
                    if correct:
                        epoch_correct += 1

                # Compute policy gradient for this query.
                if query_log_probs:
                    self.optimizer.zero_grad()
                    success_total = max(sum(query_correct), 1)
                    cost_total = max(sum(query_costs), 1e-8)
                    advantages = [
                        float(correct) / success_total - cost / cost_total
                        for correct, cost in zip(query_correct, query_costs)
                    ]
                    policy_loss = -sum(
                        advantage * log_prob
                        for advantage, log_prob in zip(advantages, query_log_probs)
                    ) / len(query_log_probs)
                    policy_loss.backward()

                    # Gradient clipping.
                    torch.nn.utils.clip_grad_norm_(
                        self.designer.parameters(), max_norm=1.0
                    )
                    self.optimizer.step()

                    replay_loss = self._replay_policy_update(cold_start_data)
                    stats["replay_losses"].append(replay_loss)

                    self._replay_buffer.extend(pending_replay_records)
                    overflow = len(self._replay_buffer) - self.config.rl_replay_capacity
                    if overflow > 0:
                        del self._replay_buffer[:overflow]

            # Epoch statistics.
            avg_reward = (
                sum(epoch_rewards) / max(1, len(epoch_rewards))
            )
            accuracy = epoch_correct / max(1, epoch_total)
            avg_cost = sum(epoch_costs) / max(1, len(epoch_costs))

            stats["epoch_rewards"].append(avg_reward)
            stats["epoch_accuracy"].append(accuracy)
            stats["epoch_costs"].append(avg_cost)

            elapsed = time.time() - epoch_start

            if verbose:
                print(
                    f"  RL Epoch {epoch + 1:3d}/{epochs} | "
                    f"Reward: {avg_reward:.4f} | "
                    f"Acc: {accuracy:.2%} | "
                    f"Cost: {avg_cost:.4f} | "
                    f"ReplayLoss: {stats['replay_losses'][-1] if stats['replay_losses'] else 0.0:.4f} | "
                    f"Time: {elapsed:.1f}s"
                )

            # Save checkpoint.
            if save_path is not None:
                ckpt_path = os.path.join(save_path, "latest_rl.pt")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": self.designer.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "replay_buffer": [
                            {
                                "query": record["query"],
                                "nodes": record["graph"].nodes,
                                "edges": record["graph"].edges,
                                "correct": record["correct"],
                                "cost": record["cost"],
                            }
                            for record in self._replay_buffer
                        ],
                        "cold_start_examples": len(cold_start_data),
                        "stats": stats,
                    },
                    ckpt_path,
                )

        return stats

    # ------------------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------------------
    def load_checkpoint(self, path: str):
        """Load a saved RL checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.designer.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._replay_buffer = [
            {
                "query": record["query"],
                "graph": GraphSpec(
                    nodes=[tuple(node) for node in record["nodes"]],
                    edges=[tuple(edge) for edge in record["edges"]],
                ),
                "correct": bool(record["correct"]),
                "cost": float(record["cost"]),
            }
            for record in checkpoint.get("replay_buffer", [])
        ]
        print(
            f"  [RLTrainer] Loaded checkpoint from epoch "
            f"{checkpoint['epoch']}"
        )


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("RL Trainer — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    cfg.device = "cpu"

    designer = HeteroDesigner(cfg)
    pool = LLMPool.from_config(cfg, use_mock=True)

    trainer = RLTrainer(cfg, designer, pool)

    # Tiny dataset.
    mini_data = [
        {"question": "What is 5 * 7?", "numeric_answer": "35"},
        {"question": "What is 10 + 20?", "numeric_answer": "30"},
    ]

    print("\n  Training for 2 RL epochs on 2 queries...")
    stats = trainer.train(
        mini_data,
        epochs=2,
        samples_per_query=2,
        verbose=True,
    )

    print(f"\n  Rewards by epoch: {[f'{r:.4f}' for r in stats['epoch_rewards']]}")
    print(f"  Accuracy by epoch: {[f'{a:.2%}' for a in stats['epoch_accuracy']]}")
    print("\n  [OK] RL trainer is functional.")
    print("=" * 60)
