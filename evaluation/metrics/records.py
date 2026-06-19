"""Typed benchmark result records."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class BenchmarkRecord:
    """A benchmark case with prediction and reference outputs."""

    benchmark: str
    task_id: str
    prompt: str
    prediction: str
    reference: str
    passed: bool = False
    notes: str = ""


@dataclass(slots=True)
class BenchmarkSuiteResult:
    """Aggregated evaluation results for a benchmark suite."""

    benchmark: str
    records: list[BenchmarkRecord] = field(default_factory=list)
    pass_at_1: float = 0.0
    pass_at_k: float = 0.0
    execution_success_rate: float = 0.0
