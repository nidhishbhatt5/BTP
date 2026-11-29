"""Deterministic paper-style partition of GSM8K training data."""

from __future__ import annotations

import random
from typing import Any


def split_cold_start_and_rl(
    train_data: list[dict[str, Any]],
    ratio: tuple[int, int] = (2, 3),
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return reproducible D_cold and D_RL partitions in the requested ratio."""
    cold_parts, rl_parts = ratio
    if cold_parts <= 0 or rl_parts <= 0:
        raise ValueError("Both cold-start and RL split parts must be positive")

    shuffled = list(train_data)
    random.Random(seed).shuffle(shuffled)
    cold_count = int(len(shuffled) * cold_parts / (cold_parts + rl_parts))
    if len(shuffled) >= 2:
        cold_count = min(max(cold_count, 1), len(shuffled) - 1)
    return shuffled[:cold_count], shuffled[cold_count:]
