"""
============================================================================
Module 3 — Binary-Star Transformer  (BSFormer)
============================================================================
The central architectural innovation of the Hetero-Designer paper
(Section 3.2).

Motivation:
    When designing a heterogeneous MAS, we need to understand how a
    query *relates* to each candidate LLM and each candidate role, AND
    how LLMs and roles relate to each other.  A flat Transformer that
    mixes all tokens together would be wasteful and lose the structural
    distinction between LLMs and roles.

    The Binary-Star Transformer solves this by creating TWO parallel
    "star" structures — one for LLMs, one for roles — and coupling
    them through cross-attention at each layer.

Architecture overview:
    ┌─────────────────────┐     ┌──────────────────────┐
    │     LLM-Star        │     │     Role-Star         │
    │                     │     │                       │
    │   ┌─── relay_L ───┐ │ ←→ │ ┌─── relay_R ───┐     │
    │   │   (query)     │ │     │ │   (query)     │     │
    │   └───────────────┘ │     │ └───────────────┘     │
    │     ↕   ↕   ↕      │     │   ↕   ↕   ↕          │
    │   llm₁ llm₂ llm₃   │     │ role₁ role₂ … roleR   │
    └─────────────────────┘     └──────────────────────┘
       per-satellite attention     per-satellite attention
                 ↕                         ↕
              cross-attention between relay_L ↔ relay_R

    Each layer updates a satellite using its own previous state, its
    initial embedding, and the previous relay state. Each relay then
    attends to its updated satellites before the two relays exchange
    information through cross-attention.

    Stacking N layers (default 4) produces query-conditioned,
    inter-dependent LLM and role representations.

Output:
    llm_features  — [M, semantic_dim]   query-conditioned LLM vectors
    role_features — [R, semantic_dim]   query-conditioned role vectors

These are consumed by the NodePredictor to score (LLM, Role) pairs.
============================================================================
"""

import sys
import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


# ========================================================================
# Building blocks
# ========================================================================

class MultiHeadAttention(nn.Module):
    """
    Standard multi-head attention (Q, K, V variant).

    This is the workhorse inside each star and for cross-attention.
    It follows the same formulation as Vaswani et al. (2017):
        Attention(Q, K, V) = softmax(Q K^T / √d_k) V

    We keep it as a separate class so we can reuse it for:
        - per-satellite attention within each star
        - relay-to-satellite attention
        - cross-attention between the two relays
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, (
            f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        # Linear projections for Q, K, V, and the output.
        self.W_q = nn.Linear(dim, dim)
        self.W_k = nn.Linear(dim, dim)
        self.W_v = nn.Linear(dim, dim)
        self.W_o = nn.Linear(dim, dim)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: [batch, Lq, dim]   (Lq = number of query tokens)
            key:   [batch, Lk, dim]   (Lk = number of key/value tokens)
            value: [batch, Lk, dim]

        Returns:
            output: [batch, Lq, dim]
        """
        B, Lq, _ = query.shape
        _, Lk, _ = key.shape

        # Project to Q, K, V  →  [batch, L, num_heads, head_dim]
        Q = self.W_q(query).view(B, Lq, self.num_heads, self.head_dim)
        K = self.W_k(key).view(B, Lk, self.num_heads, self.head_dim)
        V = self.W_v(value).view(B, Lk, self.num_heads, self.head_dim)

        # Transpose to  [batch, num_heads, L, head_dim]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Scaled dot-product attention.
        # attn_scores: [batch, num_heads, Lq, Lk]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum:  [batch, num_heads, Lq, head_dim]
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back to [batch, Lq, dim]
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(B, Lq, self.dim)
        )

        return self.W_o(attn_output)


# ========================================================================
# Single BSFormer Layer
# ========================================================================

class BinaryStarLayer(nn.Module):
    """One paper-specified satellite, relay, and cross-attention update."""

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.llm_satellite_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.role_satellite_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.llm_relay_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.role_relay_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.llm_cross_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.role_cross_attn = MultiHeadAttention(dim, num_heads, dropout)
        self.llm_satellite_norm = nn.LayerNorm(dim)
        self.role_satellite_norm = nn.LayerNorm(dim)
        self.llm_relay_norm = nn.LayerNorm(dim)
        self.role_relay_norm = nn.LayerNorm(dim)
        self.llm_cross_norm = nn.LayerNorm(dim)
        self.role_cross_norm = nn.LayerNorm(dim)

    @staticmethod
    def _update_satellites(
        current: torch.Tensor,
        initial: torch.Tensor,
        relay: torch.Tensor,
        attention: MultiHeadAttention,
        norm: nn.LayerNorm,
    ) -> torch.Tensor:
        batch, count, dim = current.shape
        relay_context = relay.expand(-1, count, -1)
        context = torch.stack((current, initial, relay_context), dim=2)
        context = context.reshape(batch * count, 3, dim)
        query = current.reshape(batch * count, 1, dim)
        updated = attention(query, context, context)
        updated = norm(F.gelu(updated))
        return updated.reshape(batch, count, dim)

    def forward(
        self,
        llm_satellites: torch.Tensor,
        role_satellites: torch.Tensor,
        initial_llm_satellites: torch.Tensor,
        initial_role_satellites: torch.Tensor,
        relay_llm: torch.Tensor,
        relay_role: torch.Tensor,
        query_emb: torch.Tensor,
    ):
        llm_satellites = self._update_satellites(
            llm_satellites, initial_llm_satellites, relay_llm,
            self.llm_satellite_attn, self.llm_satellite_norm,
        )
        role_satellites = self._update_satellites(
            role_satellites, initial_role_satellites, relay_role,
            self.role_satellite_attn, self.role_satellite_norm,
        )

        relay_llm = self.llm_relay_norm(F.gelu(self.llm_relay_attn(
            relay_llm,
            torch.cat((relay_llm, llm_satellites), dim=1),
            torch.cat((relay_llm, llm_satellites), dim=1),
        )))
        relay_role = self.role_relay_norm(F.gelu(self.role_relay_attn(
            relay_role,
            torch.cat((relay_role, role_satellites), dim=1),
            torch.cat((relay_role, role_satellites), dim=1),
        )))

        previous_llm, previous_role = relay_llm, relay_role
        llm_context = torch.cat((previous_llm, query_emb, previous_role), dim=1)
        role_context = torch.cat((previous_role, query_emb, previous_llm), dim=1)
        relay_llm = self.llm_cross_norm(F.gelu(self.llm_cross_attn(
            previous_llm, llm_context, llm_context
        )))
        relay_role = self.role_cross_norm(F.gelu(self.role_cross_attn(
            previous_role, role_context, role_context
        )))
        return llm_satellites, role_satellites, relay_llm, relay_role


# ========================================================================
# Full Binary-Star Transformer
# ========================================================================

class BinaryStarTransformer(nn.Module):
    """
    N-layer Binary-Star Transformer  (BSFormer).

    Input:
        query_emb    — [B, 1, d]        query embedding from SemanticEncoder
        llm_embs     — [B, M, d]        LLM embeddings from SemanticEncoder
        role_embs    — [B, R, d]        role embeddings from SemanticEncoder
        end_emb      — [B, 1, d]        optional text-derived termination profile

    Output without end_emb:
        llm_features  — [B, M, d]       query-conditioned LLM features
        role_features — [B, R, d]       query-conditioned role features

    With end_emb, also returns the contextualized END satellites from each
    star and the final query relay state from each star.

    The relay nodes are initialised from the query embedding and are
    discarded at the end — they serve only as information conduits.
    """

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        dim = config.semantic_dim
        num_heads = config.num_heads
        dropout = config.bsformer_dropout
        num_layers = config.bsformer_layers

        # Stack of BSFormer layers.
        self.layers = nn.ModuleList([
            BinaryStarLayer(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        query_emb: torch.Tensor,     # [B, 1, d]
        llm_embs: torch.Tensor,      # [B, M, d]
        role_embs: torch.Tensor,     # [B, R, d]
        end_emb: torch.Tensor = None,  # [B, 1, d], termination-profile embedding
    ):
        """
        Run the full BSFormer stack.

        Args:
            query_emb:  [batch, 1, semantic_dim]
            llm_embs:   [batch, M, semantic_dim]
            role_embs:  [batch, R, semantic_dim]
            end_emb:    optional [batch, 1, semantic_dim] terminal satellite

        Returns:
            Without end_emb: (llm_features [B,M,d], role_features [B,R,d]).
            With end_emb: those features, paired END satellite features, and
            the two final query relays.
        """
        # ---------------------------------------------------------------
        # Construct the initial star tokens. When supplied, the termination
        # profile is a satellite in both stars, as in the paper.
        # ---------------------------------------------------------------
        initial_llm_satellites = llm_embs
        initial_role_satellites = role_embs
        if end_emb is not None:
            initial_llm_satellites = torch.cat((llm_embs, end_emb), dim=1)
            initial_role_satellites = torch.cat((role_embs, end_emb), dim=1)
        llm_satellites = initial_llm_satellites
        role_satellites = initial_role_satellites
        relay_llm = query_emb
        relay_role = query_emb

        # ---------------------------------------------------------------
        # Pass through each BSFormer layer.
        # ---------------------------------------------------------------
        for layer in self.layers:
            (
                llm_satellites,
                role_satellites,
                relay_llm,
                relay_role,
            ) = layer(
                llm_satellites,
                role_satellites,
                initial_llm_satellites,
                initial_role_satellites,
                relay_llm,
                relay_role,
                query_emb,
            )

        if end_emb is None:
            return llm_satellites, role_satellites

        llm_features = llm_satellites[:, :-1, :]
        role_features = role_satellites[:, :-1, :]
        end_feature_llm = llm_satellites[:, -1:, :]
        end_feature_role = role_satellites[:, -1:, :]
        return (
            llm_features,
            role_features,
            end_feature_llm,
            end_feature_role,
            relay_llm,
            relay_role,
        )


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Binary-Star Transformer — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    bsformer = BinaryStarTransformer(cfg)

    B = 2       # batch size
    M = 3       # number of LLMs in the pool
    R = 6       # number of roles in the pool
    d = cfg.semantic_dim  # 128

    # Fake embeddings (normally produced by SemanticEncoder).
    query_emb = torch.randn(B, 1, d)
    llm_embs = torch.randn(B, M, d)
    role_embs = torch.randn(B, R, d)

    llm_feat, role_feat = bsformer(query_emb, llm_embs, role_embs)

    print(f"  Input query shape:       {query_emb.shape}")    # [2, 1, 128]
    print(f"  Input LLM embs shape:    {llm_embs.shape}")     # [2, 3, 128]
    print(f"  Input role embs shape:   {role_embs.shape}")     # [2, 6, 128]
    print(f"  Output LLM features:     {llm_feat.shape}")     # [2, 3, 128]
    print(f"  Output role features:    {role_feat.shape}")     # [2, 6, 128]

    # Verify shapes.
    assert llm_feat.shape == (B, M, d)
    assert role_feat.shape == (B, R, d)

    # Check gradients flow.
    loss = llm_feat.sum() + role_feat.sum()
    loss.backward()
    print("  [OK] Backward pass OK -- gradients flow through BSFormer.")

    # Parameter count.
    total = sum(p.numel() for p in bsformer.parameters())
    print(f"  Total parameters: {total:,}")
    print("=" * 60)
