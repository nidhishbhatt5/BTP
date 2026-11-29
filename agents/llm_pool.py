"""
============================================================================
Module 10 — LLM Pool Manager
============================================================================
Manages the pool of available LLMs.

Responsibilities:
    1. Register and store all available LLM instances.
    2. Provide descriptions for semantic encoding.
    3. Map indices (used by the NodePredictor) back to LLM instances.
    4. Track cumulative cost across all LLM calls.

The pool is the "catalog" that Hetero-Designer selects from when
building a MAS.  The index of an LLM in this pool corresponds directly
to the LLM indices used in the BSFormer and NodePredictor.
============================================================================
"""

import sys
import os
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig
from agents.base_llm import BaseLLM, create_mock_llm_pool


class LLMPool:
    """
    Manages the heterogeneous pool of LLMs.

    Usage:
        pool = LLMPool.from_config(config, use_mock=True)
        names = pool.get_names()
        descriptions = pool.get_descriptions()
        llm = pool.get_llm(index=0)
        response = llm.generate(prompt)
    """

    def __init__(self, llms: List[BaseLLM]):
        """
        Args:
            llms: list of BaseLLM instances.  The order determines
                  the index used by NodePredictor.
        """
        self._llms = llms

        # Cumulative cost tracker.
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: HeteroDesignerConfig,
        use_mock: bool = True,
    ) -> "LLMPool":
        """
        Create an LLMPool from the config.

        Args:
            config:   HeteroDesignerConfig.
            use_mock: if True, use MockLLMs; otherwise use real models.
        Returns:
            LLMPool instance.
        """
        if use_mock:
            llms = create_mock_llm_pool(config)
        else:
            from agents.base_llm import create_hf_llm_pool
            llms = create_hf_llm_pool(config)
        return cls(llms)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def size(self) -> int:
        """Return the number of LLMs in the pool."""
        return len(self._llms)

    def get_llm(self, index: int) -> BaseLLM:
        """
        Get the LLM at the given index.

        Args:
            index: 0-based index into the pool.

        Returns:
            BaseLLM instance.

        Raises:
            IndexError if index is out of range.
        """
        if index < 0 or index >= len(self._llms):
            raise IndexError(
                f"LLM index {index} out of range [0, {len(self._llms)})"
            )
        return self._llms[index]

    def get_names(self) -> List[str]:
        """Return a list of all LLM names."""
        return [llm.get_name() for llm in self._llms]

    def get_descriptions(self) -> List[str]:
        """Return a list of all LLM descriptions (for semantic encoding)."""
        return [llm.get_description() for llm in self._llms]

    def get_costs_per_token(self) -> List[float]:
        """Return a list of per-token costs."""
        return [llm.get_cost_per_token() for llm in self._llms]

    # ------------------------------------------------------------------
    # Cost tracking
    # ------------------------------------------------------------------

    def record_cost(
        self,
        llm_index: int,
        input_tokens: int,
        output_tokens: int,
    ):
        """
        Record tokens consumed by an LLM call for cost tracking.

        Args:
            llm_index:     which LLM was used.
            input_tokens:  number of input (prompt) tokens.
            output_tokens: number of output (generated) tokens.
        """
        cost_per_token = self._llms[llm_index].get_cost_per_token()
        total_tokens = input_tokens + output_tokens
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._total_cost += cost_per_token * total_tokens

    def get_total_cost(self) -> float:
        """Return the cumulative cost across all calls."""
        return self._total_cost

    def reset_cost(self):
        """Reset the cost tracker to zero."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0

    def get_cost_summary(self) -> dict:
        """Return a summary of cost statistics."""
        return {
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_cost": self._total_cost,
        }


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("LLM Pool — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    pool = LLMPool.from_config(cfg, use_mock=True)

    print(f"  Pool size: {pool.size()}")
    print(f"  Names:     {pool.get_names()}")
    print(f"  Costs:     {pool.get_costs_per_token()}")

    # Generate with each LLM.
    for i in range(pool.size()):
        llm = pool.get_llm(i)
        resp = llm.generate("What is 5 * 7?")
        print(f"\n  LLM {i} ({llm.get_name()}): {resp[:80]}…")

        # Simulate cost tracking.
        pool.record_cost(i, input_tokens=50, output_tokens=100)

    print(f"\n  Cost summary: {pool.get_cost_summary()}")
    print("=" * 60)
