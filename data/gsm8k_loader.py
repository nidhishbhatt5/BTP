"""
============================================================================
Module 12 — GSM8K Dataset Loader
============================================================================
Loads and parses the GSM8K (Grade School Math 8K) benchmark dataset.

GSM8K is a collection of 8.5K grade-school-level math word problems.
Each problem has a natural-language question and a detailed solution
that ends with ``#### <numeric_answer>``.

Data source:
    HuggingFace: ``openai/gsm8k`` (main split)

Parsed fields per example:
    - question:        the word problem text
    - full_answer:     the complete chain-of-thought solution
    - numeric_answer:  the final numeric value (string, extracted from ####)

Usage:
    loader = GSM8KLoader(config)
    train = loader.get_train(max_samples=100)
    test  = loader.get_test(max_samples=50)

    for ex in train:
        print(ex["question"], ex["numeric_answer"])
============================================================================
"""

import sys
import os
import re
import random
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default_config import HeteroDesignerConfig


class GSM8KLoader:
    """
    Loads GSM8K from HuggingFace and parses each example.

    The dataset is cached after the first download so subsequent
    loads are instant.
    """

    def __init__(self, config: HeteroDesignerConfig):
        self.config = config
        self._train_data = None
        self._test_data = None

    # ------------------------------------------------------------------
    # Internal: parse a single GSM8K example
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_example(example: dict) -> Dict[str, str]:
        """
        Parse a raw GSM8K example into our standard format.

        Args:
            example: dict with keys "question" and "answer" from HF.

        Returns:
            dict with keys "question", "full_answer", "numeric_answer".
        """
        question = example["question"]
        full_answer = example["answer"]

        # Extract the numeric answer after "####".
        numeric_answer = None
        match = re.search(r"####\s*([\-\d,]+\.?\d*)", full_answer)
        if match:
            numeric_answer = match.group(1).replace(",", "").strip()

        return {
            "question": question,
            "full_answer": full_answer,
            "numeric_answer": numeric_answer,
        }

    # ------------------------------------------------------------------
    # Internal: load from HuggingFace
    # ------------------------------------------------------------------
    def _load_dataset(self):
        """Load the GSM8K dataset from HuggingFace (cached after first download)."""
        if self._train_data is not None:
            return

        try:
            from datasets import load_dataset

            print("  [GSM8KLoader] Loading GSM8K from HuggingFace…")
            dataset = load_dataset("openai/gsm8k", "main")

            self._train_data = [
                self._parse_example(ex) for ex in dataset["train"]
            ]
            self._test_data = [
                self._parse_example(ex) for ex in dataset["test"]
            ]

            print(
                f"  [GSM8KLoader] Loaded {len(self._train_data)} train, "
                f"{len(self._test_data)} test examples."
            )

        except Exception as e:
            print(
                f"  [GSM8KLoader] WARNING: Could not load GSM8K from HF: {e}\n"
                f"  [GSM8KLoader] Falling back to synthetic examples for testing."
            )
            self._train_data = self._generate_synthetic(200, seed=self.config.seed)
            self._test_data = self._generate_synthetic(50, seed=self.config.seed + 1)

    # ------------------------------------------------------------------
    # Fallback: synthetic examples for offline development
    # ------------------------------------------------------------------
    @staticmethod
    def _generate_synthetic(n: int, seed: int = 42) -> List[Dict[str, str]]:
        """
        Generate simple synthetic math problems for testing when
        HuggingFace is not available.

        These are NOT real GSM8K problems — just structurally similar
        questions to test the pipeline end-to-end.
        """
        rng = random.Random(seed)
        examples = []

        templates = [
            (
                "{name} has {a} apples. {name2} gives {name} {b} more apples. "
                "How many apples does {name} have now?",
                lambda a, b: a + b,
            ),
            (
                "A store sells {a} widgets per day. After {b} days, how many "
                "widgets has the store sold in total?",
                lambda a, b: a * b,
            ),
            (
                "{name} had {a} dollars. {name} spent {b} dollars on lunch. "
                "How much money does {name} have left?",
                lambda a, b: a - b if a > b else a,
            ),
            (
                "There are {a} students in a class. Each student has {b} pencils. "
                "How many pencils are there in total?",
                lambda a, b: a * b,
            ),
            (
                "{name} reads {a} pages per hour. How many pages can {name} "
                "read in {b} hours?",
                lambda a, b: a * b,
            ),
        ]
        names = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank"]

        for _ in range(n):
            tmpl_text, tmpl_func = rng.choice(templates)
            a = rng.randint(2, 50)
            b = rng.randint(2, 20)
            name = rng.choice(names)
            name2 = rng.choice([n for n in names if n != name])

            question = tmpl_text.format(name=name, name2=name2, a=a, b=b)
            answer = tmpl_func(a, b)

            full_answer = (
                f"We need to compute the result.\n"
                f"Starting with {a} and {b}.\n"
                f"The answer is {answer}.\n"
                f"#### {answer}"
            )

            examples.append({
                "question": question,
                "full_answer": full_answer,
                "numeric_answer": str(answer),
            })

        return examples

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_train(self, max_samples: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get the training split.

        Args:
            max_samples: if set, return only the first N examples.

        Returns:
            List of dicts with keys: question, full_answer, numeric_answer.
        """
        self._load_dataset()
        data = self._train_data
        if max_samples is not None:
            data = data[:max_samples]
        return data

    def get_test(self, max_samples: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get the test split.

        Args:
            max_samples: if set, return only the first N examples.

        Returns:
            List of dicts with keys: question, full_answer, numeric_answer.
        """
        self._load_dataset()
        data = self._test_data
        if max_samples is not None:
            data = data[:max_samples]
        return data

    def get_num_train(self) -> int:
        """Return the total number of training examples."""
        self._load_dataset()
        return len(self._train_data)

    def get_num_test(self) -> int:
        """Return the total number of test examples."""
        self._load_dataset()
        return len(self._test_data)


# ========================================================================
# Smoke test
# ========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("GSM8K Loader — smoke test")
    print("=" * 60)

    cfg = HeteroDesignerConfig()
    loader = GSM8KLoader(cfg)

    train = loader.get_train(max_samples=5)
    test = loader.get_test(max_samples=3)

    print(f"\n  Train examples: {loader.get_num_train()}")
    print(f"  Test examples:  {loader.get_num_test()}")

    print("\n  --- Sample training examples ---")
    for i, ex in enumerate(train):
        print(f"\n  [{i}] Q: {ex['question'][:100]}…")
        print(f"      A: {ex['numeric_answer']}")

    print("\n  --- Sample test examples ---")
    for i, ex in enumerate(test):
        print(f"\n  [{i}] Q: {ex['question'][:100]}…")
        print(f"      A: {ex['numeric_answer']}")

    # Verify all examples have numeric answers.
    all_data = loader.get_train() + loader.get_test()
    missing = sum(1 for ex in all_data if ex["numeric_answer"] is None)
    print(f"\n  Examples missing numeric answer: {missing}")

    print("\n  ✓ GSM8K loader is ready.")
    print("=" * 60)
