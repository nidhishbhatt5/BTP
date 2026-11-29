"""
============================================================================
Module 2 — Semantic Encoder
============================================================================
Encodes natural-language descriptions of queries, LLMs, roles, and the
termination controller into fixed-size dense vectors for downstream use.

Architecture (paper Section 3.1):
    1. A frozen sentence-transformer backbone (all-MiniLM-L6-v2) maps
       arbitrary text to 384-dimensional vectors.
    2. Entity-specific projection heads shrink these 384-dim vectors down
       to `semantic_dim` (default 128) for query, LLM, and role inputs.
    3. The EndTokenRoleController description is encoded by the frozen
        sentence-transformer and query projection.

Why separate projection heads?
    Query, LLM descriptions, and role descriptions use separate projection
    heads. The END profile uses the query projection before being
    contextualized separately in both BSFormer stars.

Performance optimisation — backbone caching:
    The backbone is permanently frozen (requires_grad=False).  LLM and role
    descriptions come from the fixed config and never change across the
    entire training run.  We therefore cache the raw 384-dim backbone
    embeddings for LLMs, roles, and the end token after the first call.
    The trainable projection heads are still applied fresh each forward
    pass, so gradient flow is completely unaffected.  Only query embeddings
    are recomputed per call because each query is unique.

    This eliminates repeated sentence-transformer inference on the same
    constant strings, saving ~50 ms × N_calls on the backbone alone.

Usage:
    encoder = SemanticEncoder(config)
    q_emb       = encoder.encode_query("What is 2+2?")
    llm_embs    = encoder.encode_llms(["Qwen is ...", "Llama is ..."])
    role_embs   = encoder.encode_roles(["Mathematician ...", "Programmer ..."])
    end_emb     = encoder.get_end_embedding()
============================================================================
"""

import sys
import os

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Allow imports from the project root when running this file directly.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class ProjectionHead(nn.Module):
    """
    A small feed-forward projection:  input_dim → output_dim.

    Structure:
        Linear  →  GELU  →  Linear  →  LayerNorm

    This is the φ(·) function from the paper that maps a pre-trained
    sentence embedding into the compact semantic space used by BSFormer.
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),   # compress 384 → 128
            nn.GELU(),                           # smooth activation
            nn.Linear(output_dim, output_dim),   # refine
            nn.LayerNorm(output_dim),            # stabilise scale
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch, input_dim]
        Returns:
            Tensor of shape [batch, output_dim]
        """
        return self.net(x)


class SemanticEncoder(nn.Module):
    """
    Encodes text (queries / LLM descriptions / role descriptions) into
    fixed-size vectors of dimension `semantic_dim`.

    Components:
        backbone       — frozen sentence-transformer (all-MiniLM-L6-v2)
        query_proj     — ProjectionHead for query text
        llm_proj       — ProjectionHead for LLM description text
        role_proj      — ProjectionHead for role description text
    """

    def __init__(self, config: HeteroDesignerConfig):
        super().__init__()
        self.config = config

        # Load the frozen sentence-transformer used by the paper.
        # ---------------------------------------------------------------
        from sentence_transformers import SentenceTransformer
        self.backbone = SentenceTransformer(config.sentence_transformer_name)
        for param in self.backbone.parameters():
            param.requires_grad = False

        # ---------------------------------------------------------------
        # 2.  Projection heads — one per entity type.
        # ---------------------------------------------------------------
        self.query_proj = ProjectionHead(
            config.sentence_transformer_dim, config.semantic_dim
        )
        self.llm_proj = ProjectionHead(
            config.sentence_transformer_dim, config.semantic_dim
        )
        self.role_proj = ProjectionHead(
            config.sentence_transformer_dim, config.semantic_dim
        )

        # ---------------------------------------------------------------
        # 3.  Backbone cache for constant descriptions.
        #     The backbone is frozen, and LLM/role/end descriptions never
        #     change, so we cache the 384-dim raw embeddings after the
        #     first call.  Projection heads are still applied fresh.
        # ---------------------------------------------------------------
        self._llm_backbone_cache: torch.Tensor | None = None
        self._role_backbone_cache: torch.Tensor | None = None
        self._end_backbone_cache: torch.Tensor | None = None

    # ===================================================================
    # Internal helper: text → backbone embedding (384-dim)
    # ===================================================================
    def _encode_text(self, texts: list) -> torch.Tensor:
        """
        Run the sentence-transformer backbone on a list of strings.

        Args:
            texts: list of N strings.

        Returns:
            Tensor of shape [N, sentence_transformer_dim] on the projection
            heads' device.
        """
        device = next(self.query_proj.parameters()).device
        embeddings = self.backbone.encode(
            texts, convert_to_tensor=True, show_progress_bar=False
        )
        if not torch.is_tensor(embeddings):
            embeddings = torch.as_tensor(embeddings, device=device)
        else:
            embeddings = embeddings.to(device)
        return embeddings.detach().clone()

    def invalidate_backbone_cache(self) -> None:
        """Clear cached backbone embeddings (call if descriptions change)."""
        self._llm_backbone_cache = None
        self._role_backbone_cache = None
        self._end_backbone_cache = None

    # ===================================================================
    # Public API
    # ===================================================================
    def encode_query(self, query_text: str) -> torch.Tensor:
        """
        Encode a single query string.

        Args:
            query_text: the natural-language query, e.g.
                        "Janet's ducks lay 16 eggs per day..."

        Returns:
            Tensor of shape [1, semantic_dim].
        """
        raw = self._encode_text([query_text])       # [1, 384]
        return self.query_proj(raw)                  # [1, 128]

    def encode_llms(self, descriptions: list) -> torch.Tensor:
        """
        Encode LLM descriptions.

        The backbone is frozen and descriptions are constant, so the raw
        384-dim embeddings are computed once and cached.  The trainable
        llm_proj head is applied fresh each call so gradients flow normally.

        Args:
            descriptions: list of M description strings, one per LLM
                          in the pool.

        Returns:
            Tensor of shape [M, semantic_dim].
        """
        if self._llm_backbone_cache is None:
            self._llm_backbone_cache = self._encode_text(descriptions)  # [M, 384]
        return self.llm_proj(self._llm_backbone_cache)                   # [M, 128]

    def encode_roles(self, descriptions: list) -> torch.Tensor:
        """
        Encode role descriptions.

        The backbone is frozen and descriptions are constant, so the raw
        384-dim embeddings are computed once and cached.  The trainable
        role_proj head is applied fresh each call so gradients flow normally.

        Args:
            descriptions: list of R description strings, one per role.

        Returns:
            Tensor of shape [R, semantic_dim].
        """
        if self._role_backbone_cache is None:
            self._role_backbone_cache = self._encode_text(descriptions)  # [R, 384]
        return self.role_proj(self._role_backbone_cache)                   # [R, 128]

    def get_end_embedding(self) -> torch.Tensor:
        """
        Encode the configured termination profile through the query head.

        The end-token description is constant, so its raw backbone embedding
        is cached after the first call.

        Returns:
            Tensor of shape [1, semantic_dim].
        """
        if self._end_backbone_cache is None:
            self._end_backbone_cache = self._encode_text(
                [self.config.end_token_description]
            )                                                   # [1, 384]
        return self.query_proj(self._end_backbone_cache)        # [1, 128]


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Semantic Encoder — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    encoder = SemanticEncoder(cfg)

    # Move to CPU for testing (no GPU required).
    device = torch.device("cpu")
    encoder = encoder.to(device)

    # Encode a sample query.
    q = encoder.encode_query("What is 15% of 240?")
    print(f"  Query embedding shape:  {q.shape}")        # [1, 128]

    # Encode LLM descriptions.
    llm_embs = encoder.encode_llms(cfg.llm_descriptions)
    print(f"  LLM embeddings shape:   {llm_embs.shape}")  # [3, 128]

    # Encode some role descriptions.
    roles = [
        "A mathematician who solves equations step by step.",
        "A programmer who writes clean, efficient code.",
        "A critical reviewer who checks for errors.",
    ]
    role_embs = encoder.encode_roles(roles)
    print(f"  Role embeddings shape:  {role_embs.shape}")  # [3, 128]

    # END token.
    end = encoder.get_end_embedding()
    print(f"  END embedding shape:    {end.shape}")        # [1, 128]

    # Verify all outputs share the same dimension.
    assert q.shape[-1] == cfg.semantic_dim
    assert llm_embs.shape[-1] == cfg.semantic_dim
    assert role_embs.shape[-1] == cfg.semantic_dim
    assert end.shape[-1] == cfg.semantic_dim

    print("\n  [OK] All shapes correct.  Semantic encoder is ready.")
    print("=" * 60)
