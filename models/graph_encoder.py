"""
============================================================================
Module 4 — GRU Graph Encoder
============================================================================
Builds a representation of the partially-generated DAG node by node.
Query-conditioned attention over the encoded graph supplies the graph
state used by the NodePredictor and EdgePredictor.

Architecture (paper Section 3.3):
    Each node combines its projected LLM-role pair with sinusoidal depth
    and within-layer rank encodings. A gated sum of predecessor states is
    used as the GRU state, and query-conditioned multi-head attention reads
    all node states into the graph representation used for prediction.

Dimensions:
    node embedding after projection:  graph_dim (256)
    DAG node state:                   graph_dim (256)
============================================================================
"""

import sys
import os

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class GraphEncoder(nn.Module):
    """DAG encoder with positional features, gated messages, and attention readout."""

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        semantic_dim = config.semantic_dim   # 128
        graph_dim = config.graph_dim         # 256

        if graph_dim % 4:
            raise ValueError(
                "graph_dim must be divisible by four for DAG positional encodings"
            )

        self.node_proj = nn.Sequential(
            nn.Linear(semantic_dim * 2, graph_dim),
            nn.GELU(),
            nn.LayerNorm(graph_dim),
        )
        self.position_fusion = nn.Linear(graph_dim * 2, graph_dim)
        self.message_proj = nn.Linear(graph_dim, graph_dim, bias=False)
        self.message_gate = nn.Linear(graph_dim, graph_dim)
        self.gru = nn.GRUCell(graph_dim, graph_dim)
        self.h0 = nn.Parameter(torch.zeros(1, graph_dim))
        self.readout_query = nn.Linear(semantic_dim * 2, graph_dim)
        self.readout = nn.MultiheadAttention(
            graph_dim,
            config.num_heads,
            dropout=config.bsformer_dropout,
            batch_first=True,
        )

    # ===================================================================
    # Public API
    # ===================================================================

    def get_initial_state(
        self,
        batch_size: int,
        query_context: torch.Tensor = None,
    ) -> torch.Tensor:
        """Create the virtual query-root state used to initialize the DAG."""
        hidden = self.h0.expand(batch_size, -1)
        if query_context is None:
            return hidden
        initial_input = self._add_position(
            self.node_proj(query_context), depth=0, rank=0
        )
        return self.gru(initial_input, hidden)

    def make_node_embedding(
        self,
        llm_feature: torch.Tensor,     # [B, semantic_dim]
        role_feature: torch.Tensor,    # [B, semantic_dim]
    ) -> torch.Tensor:
        """
        Construct an unpositioned LLM-role feature for an agent node.

        Args:
            llm_feature:  [B, semantic_dim]
            role_feature: [B, semantic_dim]

        Returns:
            node_emb: [B, graph_dim]
        """
        combined = torch.cat([llm_feature, role_feature], dim=-1)
        return self.node_proj(combined)

    @staticmethod
    def node_position(
        predecessor_indices: Sequence[int],
        node_depths: Sequence[int],
    ) -> Tuple[int, int]:
        """Return the paper's longest-path depth and within-depth generation rank."""
        if predecessor_indices:
            depth = max(node_depths[index + 1] for index in predecessor_indices) + 1
        else:
            depth = 0
        rank = sum(existing_depth == depth for existing_depth in node_depths[1:])
        return depth, rank

    def _positional_encoding(
        self,
        depth: int,
        rank: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        half_dim = self.config.graph_dim // 2
        frequencies = torch.pow(
            reference.new_tensor(10000.0),
            torch.arange(
                0, half_dim, 2, device=reference.device, dtype=reference.dtype
            ) / half_dim,
        )
        values = reference.new_tensor((depth, rank)).unsqueeze(-1)
        angles = values / frequencies.unsqueeze(0)
        encoding = torch.empty(
            2, half_dim, device=reference.device, dtype=reference.dtype
        )
        encoding[:, 0::2] = torch.sin(angles)
        encoding[:, 1::2] = torch.cos(angles)
        return encoding.reshape(-1)

    def _add_position(
        self,
        node_features: torch.Tensor,
        depth: int,
        rank: int,
    ) -> torch.Tensor:
        position = self._positional_encoding(depth, rank, node_features)
        position = position.unsqueeze(0).expand(node_features.size(0), -1)
        return self.position_fusion(torch.cat((node_features, position), dim=-1))

    def step(
        self,
        node_emb: torch.Tensor,
        predecessor_embs: Optional[torch.Tensor] = None,
        depth: int = 0,
        rank: int = 0,
    ) -> torch.Tensor:
        """Encode a node from its features and gated sum of predecessor states."""
        if node_emb.ndim != 2 or node_emb.size(-1) != self.config.graph_dim:
            raise ValueError("node_emb must have shape [batch, graph_dim]")
        if depth < 0 or rank < 0:
            raise ValueError("DAG depth and rank must be non-negative")
        if predecessor_embs is None:
            incoming = torch.zeros_like(node_emb)
        else:
            if (
                predecessor_embs.ndim != 3
                or predecessor_embs.size(0) != node_emb.size(0)
                or predecessor_embs.size(-1) != self.config.graph_dim
            ):
                raise ValueError(
                    "predecessor_embs must have shape [batch, predecessors, graph_dim]"
                )
            if predecessor_embs.size(1) == 0:
                incoming = torch.zeros_like(node_emb)
            else:
                messages = self.message_proj(predecessor_embs)
                gates = torch.sigmoid(self.message_gate(predecessor_embs))
                incoming = (messages * gates).sum(dim=1)
        positioned_node = self._add_position(node_emb, depth, rank)
        return self.gru(positioned_node, incoming)

    def graph_embedding(
        self,
        node_states: torch.Tensor,
        query_context: torch.Tensor,
    ) -> torch.Tensor:
        """Attend from the query relay to all node states for the graph readout."""
        if node_states.ndim != 3 or node_states.size(1) == 0:
            raise ValueError("node_states must have shape [batch, nodes, graph_dim]")
        if node_states.size(-1) != self.config.graph_dim:
            raise ValueError("node_states last dimension must equal graph_dim")
        if query_context.ndim != 2 or query_context.size(0) != node_states.size(0):
            raise ValueError("query_context batch size must match node_states")
        query = self.readout_query(query_context).unsqueeze(1)
        graph_state, _ = self.readout(query, node_states, node_states)
        return graph_state.squeeze(1)


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Graph Encoder — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    enc = GraphEncoder(cfg)

    B = 2
    d_s = cfg.semantic_dim   # 128
    d_g = cfg.graph_dim      # 256

    query_context = torch.randn(B, 2 * d_s)
    root = enc.get_initial_state(B, query_context)
    node_states = [root]
    node_depths = [0]
    print(f"  Initial hidden:  {root.shape}")   # [2, 256]

    for t in range(3):
        llm_f = torch.randn(B, d_s)
        role_f = torch.randn(B, d_s)
        node_emb = enc.make_node_embedding(llm_f, role_f)

        # First node has no predecessors; later nodes do.
        pred_indices = [] if t == 0 else [t - 1]
        pred = None if t == 0 else node_states[-1].unsqueeze(1)
        depth, rank = enc.node_position(pred_indices, node_depths)
        node_state = enc.step(node_emb, pred, depth=depth, rank=rank)
        node_states.append(node_state)
        node_depths.append(depth)
        print(f"  After node {t}: hidden shape = {node_state.shape}")

    # Check gradients flow.
    graph_states = torch.stack(node_states, dim=1)
    graph = enc.graph_embedding(graph_states, query_context)
    loss = graph.sum()
    loss.backward()
    print("  [OK] Backward pass OK.")

    total = sum(p.numel() for p in enc.parameters())
    print(f"  Total parameters: {total:,}")
    print("=" * 60)
