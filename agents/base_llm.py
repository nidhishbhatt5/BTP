"""
============================================================================
Module 9 — Base LLM Interface
============================================================================
Abstract interface for LLM inference.  Every model in the heterogeneous
pool implements this interface so the rest of the pipeline (executor,
cold-start generator, evaluator) doesn't need to know which specific
model it's talking to.

Two implementation modes:
    1. MockLLM   — returns template-based responses for local development
                   and pipeline testing (no GPU required).
    2. HuggingFaceLLM — wraps a real HuggingFace model for actual inference
                        (requires GPU + downloaded weights).

The paper's System B (the actual LLM agents) is implemented here.
The mock mode lets us build and test the entire Hetero-Designer
pipeline on a laptop before deploying to HPC.
============================================================================
"""

import sys
import os
import re
import random
from abc import ABC, abstractmethod
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class BaseLLM(ABC):
    """
    Abstract base class for all LLM implementations.

    Every LLM in the pool must expose:
        - generate()          — produce a text response
        - generate_batch()    — produce responses for multiple prompts at once
        - get_description()   — human-readable model description
        - get_cost_per_token()— cost metric for RL reward computation
        - get_name()          — short identifier
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
    ) -> str:
        """
        Generate a response.

        Args:
            prompt:        the user prompt (query + predecessor outputs).
            system_prompt: role-specific instruction (from roles.py).
            max_tokens:    maximum number of tokens to generate.

        Returns:
            The model's text response.
        """
        ...

    def generate_batch(
        self,
        prompts: list,
        system_prompts: list | None = None,
        max_tokens: int = 512,
    ) -> list:
        """
        Generate responses for a batch of prompts.

        Default implementation calls generate() sequentially.
        Override in subclasses that support true batching for significant
        throughput gains.

        Args:
            prompts:        list of N user prompts.
            system_prompts: list of N system prompts (or None for all empty).
            max_tokens:     maximum tokens per response.

        Returns:
            List of N response strings in the same order as prompts.
        """
        if system_prompts is None:
            system_prompts = [""] * len(prompts)
        return [
            self.generate(p, s, max_tokens)
            for p, s in zip(prompts, system_prompts)
        ]

    @abstractmethod
    def get_description(self) -> str:
        """Return a human-readable description of this model."""
        ...

    @abstractmethod
    def get_cost_per_token(self) -> float:
        """Return the normalised per-token cost of this model."""
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return a short name like 'Qwen2.5-3B-Instruct'."""
        ...


# ========================================================================
# Mock LLM — for local development and pipeline testing
# ========================================================================

class MockLLM(BaseLLM):
    """
    A mock LLM that returns deterministic template-based responses.

    This is NOT a real language model.  Its purpose is to let us:
        - Test the full Hetero-Designer pipeline end-to-end
        - Generate cold-start data quickly (some graphs will
          "succeed" by chance)
        - Debug the executor, trainer, and evaluator without GPUs

    The mock has a configurable "skill level" that controls how
    often it produces the correct answer for GSM8K-style questions.
    """

    def __init__(
        self,
        name: str,
        description: str,
        cost_per_token: float,
        skill_level: float = 0.3,
        seed: int = 42,
    ):
        """
        Args:
            name:            short identifier (e.g. "MockQwen").
            description:     human-readable description.
            cost_per_token:  normalised cost per token.
            skill_level:     probability of giving a "correct" answer
                             (0 = always wrong, 1 = always right).
            seed:            random seed for reproducibility.
        """
        self.name = name
        self.description = description
        self.cost_per_token = cost_per_token
        self.skill_level = skill_level
        self.rng = random.Random(seed)

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
    ) -> str:
        """
        Generate a mock response.

        For GSM8K evaluation, the important thing is that the
        response sometimes contains the correct answer in the
        format "#### <number>".

        The mock tries to extract the expected answer from the
        prompt (if provided after "The correct answer is:") and
        returns it with probability `skill_level`.
        """
        # Try to find an expected answer in the prompt.
        # (The cold-start generator may embed it for mock testing.)
        expected = self._extract_expected_answer(prompt)

        # Decide whether to give a correct or incorrect answer.
        if expected is not None and self.rng.random() < self.skill_level:
            answer = expected
        else:
            # Generate a plausible but random number.
            answer = str(self.rng.randint(1, 100))

        response = (
            f"Let me think through this step by step.\n"
            f"Based on my analysis as a {self.name}:\n"
            f"After careful calculation, the answer is:\n"
            f"#### {answer}"
        )
        return response

    def _extract_expected_answer(self, prompt: str) -> Optional[str]:
        """
        Try to extract the expected answer from the prompt.
        This is used ONLY in mock mode for testing.
        """
        # Look for patterns like "The answer is 42" or "#### 42"
        patterns = [
            r"####\s*(\-?[\d,]+\.?\d*)",
            r"[Tt]he (?:correct )?answer is[:\s]+(\-?[\d,]+\.?\d*)",
        ]
        for pattern in patterns:
            match = re.search(pattern, prompt)
            if match:
                return match.group(1).replace(",", "")
        return None

    def get_description(self) -> str:
        return self.description

    def get_cost_per_token(self) -> float:
        return self.cost_per_token

    def get_name(self) -> str:
        return self.name


# ========================================================================
# HuggingFace LLM — for real inference on HPC
# ========================================================================

class HuggingFaceLLM(BaseLLM):
    """
    Wraps a HuggingFace Transformers model for actual inference.

    Usage:
        llm = HuggingFaceLLM(
            model_name="Qwen/Qwen2.5-3B-Instruct",
            display_name="Qwen2.5-3B-Instruct",
            description="Qwen 2.5 is a 3B ...",
            cost_per_token=0.001,
        )
        response = llm.generate("What is 2+2?", system_prompt="You are ...")

    Requirements:
        - GPU with sufficient VRAM (≥6 GB for 3B models)
        - Model weights downloaded locally or accessible via HF Hub

    This class loads the model lazily (on first generate() call)
    to avoid loading multiple large models into memory upfront.
    """

    def __init__(
        self,
        model_name: str,
        display_name: str,
        description: str,
        cost_per_token: float,
        device: str = "cuda",
        max_memory: Optional[dict] = None,
    ):
        """
        Args:
            model_name:     HuggingFace model ID or local path.
            display_name:   short name for logging.
            description:    semantic description for the encoder.
            cost_per_token: normalised cost.
            device:         "cuda" or "cpu".
            max_memory:     optional memory constraints for device_map.
        """
        self._model_name = model_name
        self._display_name = display_name
        self._description = description
        self._cost_per_token = cost_per_token
        self._device = device
        self._max_memory = max_memory

        # Lazy-loaded.
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Load the model and tokenizer (called on first generate())."""
        if self._model is not None:
            return

        print(f"  [HuggingFaceLLM] Loading {self._model_name}…")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_name, trust_remote_code=True
        )
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                torch_dtype=dtype,
                device_map="auto" if self._device == "cuda" else None,
                trust_remote_code=True,
            )
        except Exception as exc:
            # Fallback for models with multimodal or different head architecture (e.g., Gemma 3)
            try:
                from transformers import AutoModelForImageTextToText
                self._model = AutoModelForImageTextToText.from_pretrained(
                    self._model_name,
                    torch_dtype=dtype,
                    device_map="auto" if self._device == "cuda" else None,
                    trust_remote_code=True,
                )
            except Exception:
                from transformers import AutoModel
                self._model = AutoModel.from_pretrained(
                    self._model_name,
                    torch_dtype=dtype,
                    device_map="auto" if self._device == "cuda" else None,
                    trust_remote_code=True,
                )
        if self._device != "cuda":
            self._model = self._model.to(self._device)

        self._model.eval()
        print(f"  [HuggingFaceLLM] {self._model_name} loaded.")

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 512,
    ) -> str:
        """Generate a response using the real model."""
        self._load_model()

        import torch

        # Build messages. Note that Gemma models do not accept "system" role,
        # so we merge system instructions into user turn if system is present.
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        inputs = None
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                enc = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
                inputs = {k: v.to(self._model.device) for k, v in enc.items()}
            except Exception:
                # Fallback: merge system prompt into user message (required for Gemma)
                merged = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
                user_only_messages = [{"role": "user", "content": merged}]
                try:
                    enc = self._tokenizer.apply_chat_template(
                        user_only_messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        return_dict=True,
                    )
                    inputs = {k: v.to(self._model.device) for k, v in enc.items()}
                except Exception:
                    pass

        if inputs is None:
            raw_text = ""
            if system_prompt:
                raw_text += f"System: {system_prompt}\n\n"
            raw_text += f"User: {prompt}\n\nAssistant:"
            enc = self._tokenizer(raw_text, return_tensors="pt")
            inputs = {k: v.to(self._model.device) for k, v in enc.items()}

        pad_id = self._tokenizer.pad_token_id or self._tokenizer.eos_token_id

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=pad_id,
            )

        input_len = inputs["input_ids"].shape[1]
        response = self._tokenizer.decode(
            outputs[0][input_len:], skip_special_tokens=True
        )
        return response.strip()

    def get_description(self) -> str:
        return self._description

    def get_cost_per_token(self) -> float:
        return self._cost_per_token

    def get_name(self) -> str:
        return self._display_name


# ========================================================================
# Factory: create the default LLM pool
# ========================================================================

def create_mock_llm_pool(config: HeteroDesignerConfig):
    """
    Create a pool of MockLLMs matching the config's LLM pool.

    Returns:
        List[MockLLM] — one mock per model in config.llm_names.
    """
    llms = []
    for i, (name, desc, cost) in enumerate(zip(
        config.llm_names,
        config.llm_descriptions,
        config.llm_costs_per_token,
    )):
        llm = MockLLM(
            name=name,
            description=desc,
            cost_per_token=cost,
            # Give each model a slightly different skill level
            # to simulate heterogeneity.
            skill_level=0.25 + i * 0.05,
            seed=config.seed + i,
        )
        llms.append(llm)
    return llms


def create_hf_llm_pool(config: HeteroDesignerConfig):
    """
    Create a pool of HuggingFaceLLMs matching the config's LLM pool.

    The actual HuggingFace model IDs for the default pool:
        - Qwen/Qwen2.5-3B-Instruct
        - meta-llama/Llama-3.2-3B-Instruct
        - google/gemma-3-4b-it

    Returns:
        List[HuggingFaceLLM]
    """
    hf_model_ids = [
        "Qwen/Qwen2.5-3B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "google/gemma-3-4b-it",
    ]

    llms = []
    for model_id, name, desc, cost in zip(
        hf_model_ids,
        config.llm_names,
        config.llm_descriptions,
        config.llm_costs_per_token,
    ):
        llm = HuggingFaceLLM(
            model_name=model_id,
            display_name=name,
            description=desc,
            cost_per_token=cost,
            device=config.device,
        )
        llms.append(llm)
    return llms


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Base LLM — smoke test (mock mode)")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    pool = create_mock_llm_pool(cfg)

    query = "What is 15% of 240?"
    system = "You are a mathematician. Solve step by step."

    for llm in pool:
        response = llm.generate(query, system_prompt=system)
        print(f"\n  [{llm.get_name()}]")
        print(f"    Cost/token: {llm.get_cost_per_token()}")
        print(f"    Response:   {response[:120]}…")

    print("\n  [OK] All mock LLMs generated responses.")
    print("=" * 60)
