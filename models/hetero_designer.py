"""
============================================================================
Module 7 — Hetero-Designer  (Full Pipeline)
============================================================================
Combines all sub-modules into the complete Hetero-Designer model.

This is the learned MAS designer (System A in the project description).
Given a query and the available LLM/role pools, it autoregressively
generates a DAG specifying which (LLM, Role) agents to instantiate
and how they should communicate.

Complete pipeline:
    1. SemanticEncoder   — encode query, LLM descriptions, role descriptions
    2. BSFormer          — produce query-conditioned LLM/role features
    3. Loop (autoregressive graph generation):
       a. GraphEncoder.step()  — update graph context
       b. NodePredictor        — choose next (LLM, Role) or END
       c. EdgePredictor        — choose edges from existing → new node
       d. Update node list
    4. Output: GraphSpec (list of nodes + list of edges)

Two modes:
    forward()    — teacher-forced training:  given ground-truth graphs,
                   compute log-probabilities of all node/edge decisions.
    generate()   — inference:  autoregressively sample/argmax a graph.

Paper reference: Sections 3.1–3.3.
============================================================================
"""

import sys
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from models.semantic_encoder import SemanticEncoder
from models.binary_star_transformer import BinaryStarTransformer
from models.graph_encoder import GraphEncoder
from models.node_predictor import NodePredictor
from models.edge_predictor import EdgePredictor


# ========================================================================
# Data structures for representing a generated MAS graph.
# ========================================================================

@dataclass
class GraphSpec:
    """
    A specification of a heterogeneous MAS produced by Hetero-Designer.

    Fields:
        nodes:  list of (llm_index, role_index) tuples.
                e.g. [(0, 2), (1, 5), (2, 0)]
                means: node0 = LLM-0/Role-2, node1 = LLM-1/Role-5, …

        edges:  list of (src, dst) tuples.
                e.g. [(0, 1), (1, 2)]
                means: node0 → node1, node1 → node2

        Both indices are 0-based and correspond to positions in
        the respective pools.
    """
    nodes: List[Tuple[int, int]] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)

    def num_agents(self) -> int:
        return len(self.nodes)

    def __repr__(self):
        node_str = ", ".join(
            f"(LLM={l}, Role={r})" for l, r in self.nodes
        )
        edge_str = ", ".join(
            f"{s}->{d}" for s, d in self.edges
        )
        return f"GraphSpec(nodes=[{node_str}], edges=[{edge_str}])"


# ========================================================================
# Training-time output structure
# ========================================================================

@dataclass
class DesignerOutput:
    """
    Output from a teacher-forced forward pass.

    Contains all the information needed to compute the cold-start loss:
        - node_logits_list:  logits for each generation step
        - node_targets_list: ground-truth node indices for each step
        - edge_logits_list:  logits for each edge decision
        - edge_targets_list: ground-truth edge labels for each edge
    """
    node_logits_list: List[torch.Tensor] = field(default_factory=list)
    node_targets_list: List[torch.Tensor] = field(default_factory=list)
    edge_logits_list: List[torch.Tensor] = field(default_factory=list)
    edge_targets_list: List[torch.Tensor] = field(default_factory=list)


# ========================================================================
# The HeteroDesigner Module
# ========================================================================

class HeteroDesigner(nn.Module):
    """
    Full Hetero-Designer model.

    Combines:
        - SemanticEncoder
        - BinaryStarTransformer
        - GraphEncoder (GRU)
        - NodePredictor
        - EdgePredictor

    into a single nn.Module that can be trained end-to-end.
    """

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        # Sub-modules.
        self.semantic_encoder = SemanticEncoder(config)
        self.bsformer = BinaryStarTransformer(config)
        self.graph_encoder = GraphEncoder(config)
        self.node_predictor = NodePredictor(config)
        self.edge_predictor = EdgePredictor(config)

    # ===================================================================
    # Helper: run the semantic encoder + BSFormer (shared by forward
    # and generate).
    # ===================================================================
    def _encode(
        self,
        query_text: str,
        llm_descriptions: List[str],
        role_descriptions: List[str],
    ):
        """
        Encode the query, LLMs, and roles, then run BSFormer.

        Returns:
            llm_features:  [1, M, semantic_dim]
            role_features: [1, R, semantic_dim]
            end_feature:   [1, 1, 2 * semantic_dim], paired END satellites
            query_context: [1, 2 * semantic_dim], final query relay pair
        """
        # Semantic encoding.
        query_emb = self.semantic_encoder.encode_query(query_text)       # [1, d]
        llm_embs = self.semantic_encoder.encode_llms(llm_descriptions)   # [M, d]
        role_embs = self.semantic_encoder.encode_roles(role_descriptions)# [R, d]
        end_emb = self.semantic_encoder.get_end_embedding()              # [1, d]

        # Add batch dimension.
        query_emb = query_emb.unsqueeze(0)    # [1, 1, d]
        llm_embs = llm_embs.unsqueeze(0)      # [1, M, d]
        role_embs = role_embs.unsqueeze(0)     # [1, R, d]
        end_emb = end_emb.unsqueeze(0)         # [1, 1, d]

        # BSFormer contextualizes the END profile in both stars together
        # with the query-conditioned LLM and role candidates.
        (
            llm_features,
            role_features,
            end_feature_llm,
            end_feature_role,
            relay_llm,
            relay_role,
        ) = self.bsformer(
            query_emb, llm_embs, role_embs, end_emb
        )
        end_feature = torch.cat([end_feature_llm, end_feature_role], dim=-1)
        query_context = torch.cat(
            [relay_llm.squeeze(1), relay_role.squeeze(1)], dim=-1
        )

        return llm_features, role_features, end_feature, query_context

    def _validate_graph_spec(
        self,
        graph: GraphSpec,
        num_llms: int,
        num_roles: int,
    ) -> None:
        if len(graph.nodes) > self.config.max_agents:
            raise ValueError(
                f"Graph has {len(graph.nodes)} agents; maximum is "
                f"{self.config.max_agents}"
            )
        for index, (llm_index, role_index) in enumerate(graph.nodes):
            if not 0 <= llm_index < num_llms:
                raise ValueError(f"Node {index} has invalid LLM index {llm_index}")
            if not 0 <= role_index < num_roles:
                raise ValueError(f"Node {index} has invalid role index {role_index}")

        seen_edges = set()
        for source, destination in graph.edges:
            if not (0 <= source < destination < len(graph.nodes)):
                raise ValueError(
                    f"Edge {(source, destination)} must connect an earlier "
                    "node to a later node"
                )
            if (source, destination) in seen_edges:
                raise ValueError(f"Duplicate edge {(source, destination)}")
            seen_edges.add((source, destination))

    # ===================================================================
    # Inference mode: autoregressive graph generation
    # ===================================================================
    @torch.no_grad()
    def generate(
        self,
        query_text: str,
        llm_descriptions: List[str],
        role_descriptions: List[str],
        temperature: float = None,
        greedy: bool = True,
    ) -> GraphSpec:
        """
        Autoregressively generate a MAS DAG.

        Args:
            query_text:        natural-language query.
            llm_descriptions:  list of M LLM description strings.
            role_descriptions: list of R role description strings.
            temperature:       softmax temperature (default from config).
            greedy:            if True, use paper inference argmax; otherwise sample.

        Returns:
            GraphSpec with the generated nodes and edges.
        """
        if temperature is None:
            temperature = self.config.temperature
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        self.eval()

        M = len(llm_descriptions)
        R = len(role_descriptions)
        if M == 0 or R == 0:
            raise ValueError("LLM and role pools must both be non-empty")
        END_IDX = M * R   # last index in the logits = END token

        # ---------------------------------------------------------------
        # Step 1: Encode everything through SemanticEncoder + BSFormer.
        # ---------------------------------------------------------------
        llm_features, role_features, end_feature, query_context = self._encode(
            query_text, llm_descriptions, role_descriptions
        )
        # llm_features: [1, M, d_s], role_features: [1, R, d_s]

        # ---------------------------------------------------------------
        # Step 2: Initialise the graph encoder.
        # ---------------------------------------------------------------
        root_state = self.graph_encoder.get_initial_state(
            batch_size=1, query_context=query_context
        )
        graph_node_states = [root_state.squeeze(0)]
        node_depths = [0]

        graph = GraphSpec()

        # ---------------------------------------------------------------
        # Step 3: Autoregressive loop.
        # ---------------------------------------------------------------
        for _ in range(self.config.max_agents):
            node_states = torch.stack(graph_node_states, dim=0).unsqueeze(0)
            graph_context = self.graph_encoder.graph_embedding(
                node_states, query_context
            )
            # ----- Predict next node -----
            node_logits = self.node_predictor(
                graph_context, llm_features, role_features, end_feature
            )
            # node_logits: [1, M*R + 1]

            # Apply temperature.
            scaled_logits = node_logits / temperature

            if greedy:
                chosen_idx = scaled_logits.argmax(dim=-1).item()
            else:
                probs = F.softmax(scaled_logits, dim=-1)
                chosen_idx = torch.multinomial(probs, 1).item()

            # Check for END.
            if chosen_idx == END_IDX:
                break

            # Decode (LLM, Role) from flat index.
            llm_idx = chosen_idx // R
            role_idx = chosen_idx % R
            graph.nodes.append((llm_idx, role_idx))

            # ----- Build node embedding -----
            llm_feat = llm_features[:, llm_idx, :]     # [1, d_s]
            role_feat = role_features[:, role_idx, :]   # [1, d_s]
            node_emb = self.graph_encoder.make_node_embedding(
                llm_feat, role_feat
            )
            # node_emb: [1, graph_dim]

            # ----- Predict edges (if there are existing nodes) -----
            if len(graph.nodes) > 1:
                existing_embs = torch.stack(
                    graph_node_states[1:], dim=0
                ).unsqueeze(0)
                # existing_embs: [1, T, graph_dim]

                edge_mask = self.edge_predictor.predict_edges(
                    existing_embs, node_emb,
                    graph_context,
                )
                # edge_mask: [1, T]  boolean

                new_node_idx = len(graph.nodes) - 1
                for src_idx in range(edge_mask.size(1)):
                    if edge_mask[0, src_idx].item():
                        graph.edges.append((src_idx, new_node_idx))

            # ----- Compute predecessor embedding for the GRU step -----
            # Predecessors are nodes with edges pointing to this new node.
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

            depth, rank = self.graph_encoder.node_position(
                pred_indices, node_depths
            )
            node_state = self.graph_encoder.step(
                node_emb, pred_embs, depth=depth, rank=rank
            )

            graph_node_states.append(node_state.squeeze(0))
            node_depths.append(depth)

        return graph

    # ===================================================================
    # Training mode: teacher-forced forward pass
    # ===================================================================
    def forward(
        self,
        query_text: str,
        llm_descriptions: List[str],
        role_descriptions: List[str],
        target_graph: GraphSpec,
    ) -> DesignerOutput:
        """
        Teacher-forced forward pass for supervised (cold-start) training.

        Given a ground-truth graph, we step through the generation
        sequence and record the logits at each step so the loss can
        be computed externally.

        The generation order follows the node order in target_graph.nodes.
        The target at each step is the actual (LLM, Role) that was
        chosen in the ground truth.  After the last real node, the
        target is the END token.

        Args:
            query_text:        query string.
            llm_descriptions:  list of M LLM descriptions.
            role_descriptions: list of R role descriptions.
            target_graph:      ground-truth GraphSpec.

        Returns:
            DesignerOutput with logits and targets for loss computation.
        """
        M = len(llm_descriptions)
        R = len(role_descriptions)
        if M == 0 or R == 0:
            raise ValueError("LLM and role pools must both be non-empty")
        self._validate_graph_spec(target_graph, M, R)
        END_IDX = M * R

        # Encode.
        llm_features, role_features, end_feature, query_context = self._encode(
            query_text, llm_descriptions, role_descriptions
        )

        root_state = self.graph_encoder.get_initial_state(
            batch_size=1, query_context=query_context
        )
        graph_node_states = [root_state.squeeze(0)]
        node_depths = [0]
        output = DesignerOutput()

        num_nodes = len(target_graph.nodes)
        emit_end = num_nodes < self.config.max_agents

        for step in range(num_nodes + int(emit_end)):
            node_states = torch.stack(graph_node_states, dim=0).unsqueeze(0)
            graph_context = self.graph_encoder.graph_embedding(
                node_states, query_context
            )
            # ----- Node prediction -----
            node_logits = self.node_predictor(
                graph_context, llm_features, role_features, end_feature
            )
            # node_logits: [1, M*R+1]
            output.node_logits_list.append(node_logits)

            if step == num_nodes:
                # After all nodes, the target is END.
                target_idx = END_IDX
            else:
                # Target is the ground-truth node.
                llm_idx, role_idx = target_graph.nodes[step]
                target_idx = llm_idx * R + role_idx

            target_tensor = torch.tensor(
                [target_idx], device=node_logits.device, dtype=torch.long
            )
            output.node_targets_list.append(target_tensor)

            if step == num_nodes:
                # We've emitted the END token — stop.
                break

            # ----- Build node embedding -----
            llm_idx, role_idx = target_graph.nodes[step]
            llm_feat = llm_features[:, llm_idx, :]
            role_feat = role_features[:, role_idx, :]
            node_emb = self.graph_encoder.make_node_embedding(
                llm_feat, role_feat
            )

            # ----- Edge prediction (if there are existing nodes) -----
            if len(graph_node_states) > 1:
                existing_embs = torch.stack(
                    graph_node_states[1:], dim=0
                ).unsqueeze(0)
                # existing_embs: [1, T, graph_dim]

                edge_logits = self.edge_predictor(
                    existing_embs, node_emb, graph_context
                )
                # edge_logits: [1, T]
                output.edge_logits_list.append(edge_logits)

                # Build ground-truth edge targets.
                T = len(graph_node_states) - 1
                edge_targets = torch.zeros(
                    1, T, device=edge_logits.device
                )
                for (src, dst) in target_graph.edges:
                    if dst == step:
                        edge_targets[0, src] = 1.0

                output.edge_targets_list.append(edge_targets)

            # ----- Predecessor aggregation -----
            pred_indices = [
                src for (src, dst) in target_graph.edges
                if dst == step
            ]
            if pred_indices:
                pred_embs = torch.stack(
                    [graph_node_states[i + 1] for i in pred_indices]
                ).unsqueeze(0)
            else:
                pred_embs = None

            depth, rank = self.graph_encoder.node_position(
                pred_indices, node_depths
            )
            node_state = self.graph_encoder.step(
                node_emb, pred_embs, depth=depth, rank=rank
            )
            graph_node_states.append(node_state.squeeze(0))
            node_depths.append(depth)

        return output

    # ===================================================================
    # Loss computation  (convenience — can also be done externally)
    # ===================================================================
    def compute_cold_start_loss(
        self,
        output: DesignerOutput,
        graph_cost: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute the cold-start training loss from a DesignerOutput.

        L_cold = α · L_node  +  (1 - α) · L_edge

        For one successful graph, L_node and L_edge are summed negative
        log-likelihoods and weighted by (1 - lambda_prime * C).

        Args:
            output: DesignerOutput from self.forward()

        Returns:
            Scalar loss tensor.
        """
        alpha = self.config.alpha
        lambda_prime = self.config.cold_start_cost_penalty
        if lambda_prime not in (15.0, 25.0):
            raise ValueError("cold_start_cost_penalty must be 15 or 25")
        normalized_cost = graph_cost / self.config.cold_start_cost_divisor
        cost_weight = 1.0 - lambda_prime * normalized_cost

        # ----- Node loss -----
        node_losses = []
        for logits, target in zip(
            output.node_logits_list, output.node_targets_list
        ):
            loss = F.cross_entropy(logits, target, reduction="sum")
            node_losses.append(loss)

        L_node = torch.stack(node_losses).sum()

        # ----- Edge loss -----
        if len(output.edge_logits_list) > 0:
            edge_losses = []
            for logits, target in zip(
                output.edge_logits_list, output.edge_targets_list
            ):
                loss = F.binary_cross_entropy_with_logits(
                    logits, target, reduction="sum"
                )
                edge_losses.append(loss)
            L_edge = torch.stack(edge_losses).sum()
        else:
            L_edge = torch.tensor(0.0, device=L_node.device)

        # ----- Combined loss -----
        L_cold = cost_weight * (alpha * L_node + (1 - alpha) * L_edge)

        return L_cold


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Hetero-Designer — full pipeline smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    # Use CPU for testing.
    cfg.device = "cpu"
    designer = HeteroDesigner(cfg)

    query = "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast."
    llm_descs = cfg.llm_descriptions
    role_descs = [
        "A mathematician.", "A programmer.", "A critical reviewer.",
        "A general reasoner.", "A domain expert.", "A final synthesizer.",
    ]
    M = len(llm_descs)
    R = len(role_descs)

    # ------------------------------------------------------------------
    # Test 1: Inference (generate)
    # ------------------------------------------------------------------
    print("\n  [Test 1] Generating a graph (inference mode)...")
    graph = designer.generate(
        query, llm_descs, role_descs, greedy=True
    )
    print(f"  Generated graph: {graph}")
    print(f"  Number of agents: {graph.num_agents()}")

    # ------------------------------------------------------------------
    # Test 2: Teacher-forced forward pass
    # ------------------------------------------------------------------
    print("\n  [Test 2] Teacher-forced forward pass...")
    target = GraphSpec(
        nodes=[(0, 0), (1, 2), (2, 5)],    # 3 agents
        edges=[(0, 1), (1, 2)],             # chain topology
    )
    output = designer.forward(query, llm_descs, role_descs, target)
    print(f"  Node logits steps: {len(output.node_logits_list)}")
    print(f"  Edge logits steps: {len(output.edge_logits_list)}")

    # ------------------------------------------------------------------
    # Test 3: Cold-start loss
    # ------------------------------------------------------------------
    print("\n  [Test 3] Computing cold-start loss...")
    loss = designer.compute_cold_start_loss(output)
    print(f"  Loss: {loss.item():.4f}")

    # Backward pass.
    loss.backward()
    print("  [OK] Backward pass OK -- full pipeline is differentiable.")

    # ------------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------------
    total = sum(p.numel() for p in designer.parameters())
    trainable = sum(
        p.numel() for p in designer.parameters() if p.requires_grad
    )
    print(f"\n  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print("=" * 60)
