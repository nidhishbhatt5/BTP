"""
============================================================================
Module 5 — Node Predictor
============================================================================
Predicts which (LLM, Role) pair to add as the next node in the DAG,
or the END token (stop generating).

Architecture (paper Section 3.3):
    The graph encoder produces a hidden state  h  ∈ R^{graph_dim}
    that summarises the graph built so far.

    For each candidate node (LLM_i, Role_j), we form a *joint* key
    by concatenating the BSFormer's query-conditioned features and
    projecting:
        k_{ij} = W_k · [llm_feature_i ; role_feature_j]

    We also form a query vector from the graph hidden state:
        q = W_q · h

    The score for each candidate is:
        score(i, j) = q · k_{ij}  /  sqrt(d)

    Plus a special score for the END token:
        score(END) = q · k_end

    A softmax over all (M × R + 1) candidates gives the probability
    distribution for node selection.

Candidate space:
    With M = 3 LLMs and R = 6 roles, we have:
        3 × 6 = 18 regular candidates  +  1 END  =  19 total

Training:
    Cross-entropy loss on the correct node at each generation step.

Inference:
    Sample from the distribution (or argmax / top-k).
============================================================================
"""

import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class NodePredictor(nn.Module):
    """
    Predicts the next (LLM, Role) pair or END token.

    Inputs:
        graph_hidden  — [B, graph_dim]           from GraphEncoder
        llm_features  — [B, M, semantic_dim]     from BSFormer
        role_features — [B, R, semantic_dim]     from BSFormer
        end_feature   — [B, 1, 2*semantic_dim]   contextualized END features

    Output:
        logits — [B, M*R + 1]   raw scores for each candidate
        (last index = END token)
    """

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        graph_dim = config.graph_dim           # 256
        semantic_dim = config.semantic_dim     # 128

        # ---------------------------------------------------------------
        # Query projection:  graph_hidden → q  ∈ R^semantic_dim
        # We project graph_dim (256) down to semantic_dim (128) so
        # that the dot product with keys is in the semantic space.
        # ---------------------------------------------------------------
        self.query_proj = nn.Sequential(
            nn.Linear(graph_dim, semantic_dim),
            nn.GELU(),
            nn.LayerNorm(semantic_dim),
        )

        # ---------------------------------------------------------------
        # Key projection for (LLM, Role) pairs.
        # Input: concat of llm_feature and role_feature  [2 * semantic_dim]
        # Output: key vector [semantic_dim]
        # ---------------------------------------------------------------
        self.key_proj = nn.Sequential(
            nn.Linear(semantic_dim * 2, semantic_dim),
            nn.GELU(),
            nn.LayerNorm(semantic_dim),
        )

        # ---------------------------------------------------------------
        # Key projection for the END token.
        # ---------------------------------------------------------------
        self.end_key_proj = nn.Sequential(
            nn.Linear(semantic_dim, semantic_dim),
            nn.GELU(),
            nn.LayerNorm(semantic_dim),
        )

        # Scaling factor for the dot product.
        self.scale = math.sqrt(semantic_dim)

    def forward(
        self,
        graph_hidden: torch.Tensor,    # [B, graph_dim]
        llm_features: torch.Tensor,    # [B, M, semantic_dim]
        role_features: torch.Tensor,   # [B, R, semantic_dim]
        end_feature: torch.Tensor,     # [B, 1, 2*d] pair of contextualized END features
    ) -> torch.Tensor:
        """
        Compute logits over all candidate nodes.

        The candidates are ordered as:
            [ (llm_0, role_0), (llm_0, role_1), …, (llm_0, role_{R-1}),
              (llm_1, role_0), …,
              …,
              (llm_{M-1}, role_{R-1}),
              END ]

        So candidate index  i*R + j  corresponds to  (llm_i, role_j),
        and the last index  M*R  is END.

        Args:
            graph_hidden:  [B, graph_dim]
            llm_features:  [B, M, semantic_dim]
            role_features: [B, R, semantic_dim]
            end_feature:   [B, 1, 2*semantic_dim]

        Returns:
            logits: [B, M*R + 1]
        """
        B = graph_hidden.size(0)
        M = llm_features.size(1)
        R = role_features.size(1)

        # ----- Query vector from graph hidden state -----
        q = self.query_proj(graph_hidden)        # [B, semantic_dim]
        q = q.unsqueeze(1)                       # [B, 1, semantic_dim]

        # ----- Build keys for all (LLM, Role) combinations -----
        # Expand LLM features:  [B, M, 1, d] → [B, M, R, d]
        llm_exp = llm_features.unsqueeze(2).expand(B, M, R, -1)
        # Expand role features: [B, 1, R, d] → [B, M, R, d]
        role_exp = role_features.unsqueeze(1).expand(B, M, R, -1)

        # Concatenate:  [B, M, R, 2*semantic_dim]
        pair_cat = torch.cat([llm_exp, role_exp], dim=-1)

        # Flatten to [B, M*R, 2*semantic_dim] for the projection.
        pair_flat = pair_cat.view(B, M * R, -1)

        # Project to keys:  [B, M*R, semantic_dim]
        keys = self.key_proj(pair_flat)

        # ----- END key -----
        # In the paper, END is a (LLM-star END, Role-star END) pair and uses
        # the same joint key projection as every ordinary LLM-role pair.
        if end_feature.size(-1) == 2 * self.config.semantic_dim:
            end_key = self.key_proj(end_feature)
        else:
            # Compatibility for direct callers using the former single-vector API.
            end_key = self.end_key_proj(end_feature)

        # ----- Concatenate all keys -----
        all_keys = torch.cat([keys, end_key], dim=1)  # [B, M*R+1, semantic_dim]

        # ----- Dot-product scores -----
        # q: [B, 1, d],  all_keys: [B, M*R+1, d]
        # scores: [B, 1, M*R+1]  →  [B, M*R+1]
        logits = torch.bmm(q, all_keys.transpose(1, 2)).squeeze(1)
        logits = logits / self.scale

        return logits

    def decode_index(self, index: int, num_roles: int):
        """
        Convert a flat candidate index back to (llm_idx, role_idx) or END.

        Args:
            index:     integer in [0, M*R]
            num_roles: R (number of roles in the pool)

        Returns:
            (llm_idx, role_idx) tuple, or ("END", None) if index == M*R.
        """
        total_pairs = index  # in practice = M * R for END
        # We don't know M here, but if index >= some threshold it's END.
        # The caller should compare index == M * num_roles.
        llm_idx = index // num_roles
        role_idx = index % num_roles
        return llm_idx, role_idx


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Node Predictor — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    predictor = NodePredictor(cfg)

    B = 2
    M = 3   # LLMs
    R = 6   # roles
    d_g = cfg.graph_dim       # 256
    d_s = cfg.semantic_dim    # 128

    graph_h = torch.randn(B, d_g)
    llm_f = torch.randn(B, M, d_s)
    role_f = torch.randn(B, R, d_s)
    end_f = torch.randn(B, 1, d_s)

    logits = predictor(graph_h, llm_f, role_f, end_f)
    print(f"  Logits shape: {logits.shape}")      # [2, 19]  = 3*6+1
    assert logits.shape == (B, M * R + 1)

    # Convert to probabilities.
    probs = F.softmax(logits, dim=-1)
    print(f"  Probs sum:    {probs.sum(dim=-1)}")  # should be [1, 1]

    # Check gradients.
    loss = logits.sum()
    loss.backward()
    print("  [OK] Backward pass OK.")

    # Decode a sample index.
    idx = 7   # = LLM 1, Role 1  (7 // 6 = 1,  7 % 6 = 1)
    llm_i, role_i = predictor.decode_index(idx, R)
    print(f"  Index {idx} → LLM {llm_i}, Role {role_i}")

    total = sum(p.numel() for p in predictor.parameters())
    print(f"  Total parameters: {total:,}")
    print("=" * 60)
