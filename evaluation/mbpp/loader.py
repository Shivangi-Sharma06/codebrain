"""MBPP benchmark and sample loaders with graceful fallback data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class MBPPExample:
    """A minimal MBPP-style task for dataset formatting."""

    task_id: str
    prompt: str
    tests: list[str]
    canonical_solution: str


@dataclass(slots=True)
class BenchmarkRecord:
    """MBPP benchmark record with prompt and reference code."""

    task_id: str
    prompt: str
    reference: str


DEFAULT_MBPP_SAMPLE = [
    MBPPExample(
        task_id="mbpp_001",
        prompt="Write a function that returns the sum of a list of numbers.",
        tests=["assert solve([1, 2, 3]) == 6"],
        canonical_solution="def solve(values):\n    return sum(values)",
    ),
    MBPPExample(
        task_id="mbpp_002",
        prompt="Write a function that reverses a list.",
        tests=["assert solve([1, 2, 3]) == [3, 2, 1]"],
        canonical_solution="def solve(values):\n    return list(reversed(values))",
    ),
]


def _sample_path() -> Path:
    return Path(__file__).resolve().parent / "sample_benchmark.jsonl"


def load_mbpp_samples(root: Path | None = None) -> list[MBPPExample]:
    """Load MBPP tasks for dataset formatting and local fallback use."""

    if root is None:
        return list(DEFAULT_MBPP_SAMPLE)
    sample_path = root / "mbpp_samples.jsonl"
    if not sample_path.exists():
        return list(DEFAULT_MBPP_SAMPLE)
    examples: list[MBPPExample] = []
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(MBPPExample(**row))
    return examples


def load_mbpp_benchmark(limit: int = 16) -> list[BenchmarkRecord]:
    """Load MBPP from datasets or the bundled fallback file."""

    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return _load_local_samples(limit)
    try:
        dataset = load_dataset("mbpp", split="test")
    except Exception:
        return _load_local_samples(limit)
    records: list[BenchmarkRecord] = []
    for row in dataset.select(range(min(limit, len(dataset)))):
        records.append(
            BenchmarkRecord(
                task_id=str(row.get("task_id", row.get("index", "task"))),
                prompt=str(row.get("text", row.get("prompt", ""))),
                reference=str(row.get("code", row.get("answer", ""))),
            )
        )
    return records or _load_local_samples(limit)


def _load_local_samples(limit: int) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    if not _sample_path().exists():
        return records
    with _sample_path().open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                payload = json.loads(line)
                records.append(BenchmarkRecord(**payload))
            if len(records) >= limit:
                break
    return records
