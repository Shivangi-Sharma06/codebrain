"""Deterministic evaluation metrics used by the benchmark runner."""

from __future__ import annotations

from collections.abc import Iterable


def pass_at_1(prediction: str, reference: str) -> float:
    """Return 1.0 when a prediction exactly matches the reference."""

    return float(prediction.strip() == reference.strip())


def pass_at_k(predictions: Iterable[str], reference: str, k: int = 5) -> float:
    """Compute a simple pass@k score over a sequence of predictions."""

    evaluated = [prediction.strip() == reference.strip() for prediction in list(predictions)[:k]]
    return float(any(evaluated))


def execution_success_rate(results: Iterable[bool]) -> float:
    """Compute the fraction of execution attempts that succeeded."""

    outcomes = list(results)
    if not outcomes:
        return 0.0
    return sum(1 for outcome in outcomes if outcome) / len(outcomes)
