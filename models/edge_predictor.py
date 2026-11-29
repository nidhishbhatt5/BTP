"""
============================================================================
Module 6 — Edge Predictor
============================================================================
After a new node is selected, the EdgePredictor decides which existing
nodes should have directed edges pointing TO the new node.

Architecture (paper Section 3.3):
    For each existing node  v_i  and the new node  v_new:
        1. Concatenate:  [emb(v_i),  emb(v_new),  h_graph]
        2. MLP → scalar → sigmoid → probability p(edge v_i → v_new)

    During training:
        Binary cross-entropy loss on each possible edge.

    During inference:
        Edge is created when  p >= edge_threshold (default 0.5).

Why the graph hidden state?
    Including h_graph in the input lets the model condition edge
    decisions on the *global* structure of the graph (e.g., how many
    agents have been added so far, what topology has been formed).

Note on DAG constraint:
    Edges always point FROM existing nodes TO the new node.  Because
    nodes are added sequentially, this automatically guarantees the
    result is a DAG (no cycles).
============================================================================
"""

import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class EdgePredictor(nn.Module):
    """
    Predicts binary edges from each existing node to the newly added node.

    Input:
        existing_node_embs  — [B, T, graph_dim]    embeddings of nodes 0..T-1
        new_node_emb        — [B, graph_dim]        embedding of node T
        graph_hidden        — [B, graph_dim]        current graph context

    Output:
        edge_logits — [B, T]    raw logits (apply sigmoid for probabilities)
    """

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        graph_dim = config.graph_dim   # 256

        # ---------------------------------------------------------------
        # The MLP receives the concatenation of three vectors:
        #   [existing_node_emb, new_node_emb, graph_hidden]
        # each of dimension graph_dim, so the input is 3 * graph_dim.
        # ---------------------------------------------------------------
        self.edge_mlp = nn.Sequential(
            nn.Linear(graph_dim * 3, graph_dim),
            nn.GELU(),
            nn.Linear(graph_dim, graph_dim // 2),
            nn.GELU(),
            nn.Linear(graph_dim // 2, 1),   # scalar logit per edge
        )

    def forward(
        self,
        existing_node_embs: torch.Tensor,   # [B, T, graph_dim]
        new_node_emb: torch.Tensor,         # [B, graph_dim]
        graph_hidden: torch.Tensor,         # [B, graph_dim]
    ) -> torch.Tensor:
        """
        Compute edge logits from each existing node to the new node.

        Args:
            existing_node_embs: [B, T, graph_dim]
                Embeddings of the T nodes already in the graph.
            new_node_emb: [B, graph_dim]
                Embedding of the newly selected node.
            graph_hidden: [B, graph_dim]
                Current graph encoder hidden state.

        Returns:
            edge_logits: [B, T]
                Raw logits.  Apply torch.sigmoid() to get probabilities.
        """
        B, T, _ = existing_node_embs.shape

        # Expand new_node_emb and graph_hidden to match the T dimension.
        # [B, graph_dim] → [B, T, graph_dim]
        new_exp = new_node_emb.unsqueeze(1).expand(B, T, -1)
        graph_exp = graph_hidden.unsqueeze(1).expand(B, T, -1)

        # Concatenate:  [B, T, 3 * graph_dim]
        mlp_input = torch.cat([existing_node_embs, new_exp, graph_exp], dim=-1)

        # MLP → [B, T, 1] → [B, T]
        edge_logits = self.edge_mlp(mlp_input).squeeze(-1)

        return edge_logits

    def predict_edges(
        self,
        existing_node_embs: torch.Tensor,
        new_node_emb: torch.Tensor,
        graph_hidden: torch.Tensor,
        threshold: float = None,
    ) -> torch.Tensor:
        """
        Convenience method for inference: returns a binary mask of edges.

        Args:
            existing_node_embs: [B, T, graph_dim]
            new_node_emb:       [B, graph_dim]
            graph_hidden:       [B, graph_dim]
            threshold:          sigmoid threshold (default from config)

        Returns:
            edge_mask: [B, T]   boolean tensor (True = edge exists)
        """
        if threshold is None:
            threshold = self.config.edge_threshold

        logits = self.forward(existing_node_embs, new_node_emb, graph_hidden)
        probs = torch.sigmoid(logits)
        return probs >= threshold


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Edge Predictor — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    predictor = EdgePredictor(cfg)

    B = 2
    T = 3   # 3 existing nodes
    d_g = cfg.graph_dim  # 256

    existing = torch.randn(B, T, d_g)
    new_node = torch.randn(B, d_g)
    graph_h = torch.randn(B, d_g)

    logits = predictor(existing, new_node, graph_h)
    print(f"  Edge logits shape: {logits.shape}")         # [2, 3]
    assert logits.shape == (B, T)

    probs = torch.sigmoid(logits)
    print(f"  Edge probs:        {probs[0].tolist()}")

    mask = predictor.predict_edges(existing, new_node, graph_h)
    print(f"  Edge mask:         {mask[0].tolist()}")

    # Check gradients.
    loss = logits.sum()
    loss.backward()
    print("  [OK] Backward pass OK.")

    total = sum(p.numel() for p in predictor.parameters())
    print(f"  Total parameters: {total:,}")
    print("=" * 60)
