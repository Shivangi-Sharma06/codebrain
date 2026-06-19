"""HumanEval benchmark and sample loaders with graceful fallback data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class HumanEvalExample:
    """A minimal HumanEval-style task for dataset formatting."""

    task_id: str
    prompt: str
    canonical_solution: str


@dataclass(slots=True)
class BenchmarkRecord:
    """A single benchmark task and reference solution."""

    task_id: str
    prompt: str
    reference: str


DEFAULT_HUMANEVAL_SAMPLE = [
    HumanEvalExample(
        task_id="human_eval_001",
        prompt="Write a function that returns the maximum of a list of integers.",
        canonical_solution="def solve(values):\n    return max(values)",
    ),
    HumanEvalExample(
        task_id="human_eval_002",
        prompt="Write a function that checks whether a string is a palindrome.",
        canonical_solution="def solve(text):\n    return text == text[::-1]",
    ),
]


def _sample_path() -> Path:
    return Path(__file__).resolve().parent / "sample_benchmark.jsonl"


def load_humaneval_samples(root: Path | None = None) -> list[HumanEvalExample]:
    """Load HumanEval tasks for dataset formatting and local fallback use."""

    if root is None:
        return list(DEFAULT_HUMANEVAL_SAMPLE)
    sample_path = root / "humaneval_samples.jsonl"
    if not sample_path.exists():
        return list(DEFAULT_HUMANEVAL_SAMPLE)
    examples: list[HumanEvalExample] = []
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(HumanEvalExample(**row))
    return examples


def load_humaneval_benchmark(limit: int = 16) -> list[BenchmarkRecord]:
    """Load HumanEval from datasets or the bundled fallback file."""

    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return _load_local_samples(limit)
    try:
        dataset = load_dataset("openai_humaneval", split="test")
    except Exception:
        return _load_local_samples(limit)
    records: list[BenchmarkRecord] = []
    for row in dataset.select(range(min(limit, len(dataset)))):
        records.append(
            BenchmarkRecord(
                task_id=str(row.get("task_id", "task")),
                prompt=str(row.get("prompt", "")),
                reference=str(row.get("canonical_solution", "")),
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
