"""Deterministic code-generation metrics used by the offline evaluator."""

from __future__ import annotations

from collections.abc import Iterable


def pass_at_1(prediction: str, reference: str) -> float:
    """Return 1.0 when the prediction exactly matches the reference."""

    return float(prediction.strip() == reference.strip())


def pass_at_k(predictions: Iterable[str], reference: str, k: int = 5) -> float:
    """Compute a simple pass@k proxy on exact string matches."""

    top_k = list(predictions)[:k]
    if not top_k:
        return 0.0
    return float(any(prediction.strip() == reference.strip() for prediction in top_k))


def execution_success_rate(outcomes: Iterable[bool]) -> float:
    """Compute the fraction of successful executions."""

    values = list(outcomes)
    if not values:
        return 0.0
    return sum(values) / len(values)
