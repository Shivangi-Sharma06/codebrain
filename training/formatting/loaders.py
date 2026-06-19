"""Dataset loaders and normalization helpers for CodeBrain."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.humaneval.loader import load_humaneval_samples
from evaluation.mbpp.loader import load_mbpp_samples


@dataclass(slots=True)
class TrainingExample:
    """Unified instruction-tuning example used across the training pipeline."""

    instruction: str
    context: str
    response: str


_SAMPLE_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "samples" / "code_generation_samples.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def load_sample_examples() -> list[TrainingExample]:
    """Load bundled sample examples for offline training and testing."""

    payloads = _read_jsonl(_SAMPLE_DATA_PATH)
    if not payloads:
        payloads = [
            {
                "instruction": "Build an async FastAPI backend using PostgreSQL.",
                "context": "Use SQLAlchemy, Pydantic, and clean architecture principles.",
                "response": "Create router, service, and repository layers with async database sessions.",
            },
            {
                "instruction": "Write a QLoRA training script for Qwen2.5-Coder-7B-Instruct.",
                "context": "Use PEFT, TRL, and a local sample dataset fallback.",
                "response": "Configure dataset loading, LoRA adapters, and a trainer loop with checkpoints.",
            },
        ]
    return [TrainingExample(**payload) for payload in payloads]


def load_codesearchnet_examples(limit: int = 32) -> list[TrainingExample]:
    """Load CodeSearchNet-style examples or fall back to bundled samples."""

    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return load_sample_examples()[:limit]

    try:
        dataset = load_dataset("code_search_net", "python", split="train")
    except Exception:
        return load_sample_examples()[:limit]

    examples: list[TrainingExample] = []
    for row in dataset.select(range(min(limit, len(dataset)))):
        instruction = str(row.get("func_name") or row.get("docstring") or "Generate code from context")
        context = str(row.get("docstring") or row.get("whole_func_string") or "")
        response = str(row.get("whole_func_string") or row.get("code") or "")
        examples.append(TrainingExample(instruction=instruction, context=context, response=response))
    return examples or load_sample_examples()[:limit]


def load_mbpp_examples(limit: int = 32) -> list[TrainingExample]:
    """Load MBPP-style examples or fall back to bundled samples."""

    examples = [
        TrainingExample(
            instruction=example.prompt,
            context="\n".join(example.tests),
            response=example.canonical_solution,
        )
        for example in load_mbpp_samples()
    ]
    return examples[:limit] or load_sample_examples()[:limit]


def load_humaneval_examples(limit: int = 32) -> list[TrainingExample]:
    """Load HumanEval-style examples or fall back to bundled samples."""

    examples = [
        TrainingExample(
            instruction=example.prompt,
            context="HumanEval sample",
            response=example.canonical_solution,
        )
        for example in load_humaneval_samples()
    ]
    return examples[:limit] or load_sample_examples()[:limit]


def load_mbpp_format(root: Path | None = None) -> list[dict[str, str]]:
    """Return MBPP rows in the canonical instruction/context/response shape."""

    _ = root
    return [asdict(example) for example in load_mbpp_examples()]


def load_humaneval_format(root: Path | None = None) -> list[dict[str, str]]:
    """Return HumanEval rows in the canonical instruction/context/response shape."""

    _ = root
    return [asdict(example) for example in load_humaneval_examples()]


def load_codesearchnet(root: Path | None = None) -> list[dict[str, str]]:
    """Return CodeSearchNet rows in the canonical instruction/context/response shape."""

    _ = root
    return [asdict(example) for example in load_codesearchnet_examples()]


def load_training_examples(source: str = "samples", limit: int = 32) -> list[TrainingExample]:
    """Route to the requested dataset source."""

    source_key = source.lower()
    loaders: dict[str, list[TrainingExample]] = {
        "samples": load_sample_examples(),
        "codesearchnet": load_codesearchnet_examples(limit=limit),
        "mbpp": load_mbpp_examples(limit=limit),
        "humaneval": load_humaneval_examples(limit=limit),
    }
    return loaders.get(source_key, load_sample_examples())[:limit]


def normalize_example(payload: dict[str, Any]) -> TrainingExample:
    """Normalize arbitrary raw payloads into the target training schema."""

    return TrainingExample(
        instruction=str(payload.get("instruction") or payload.get("prompt") or ""),
        context=str(payload.get("context") or payload.get("reference") or ""),
        response=str(payload.get("response") or payload.get("solution") or payload.get("code") or ""),
    )
