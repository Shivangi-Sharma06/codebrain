"""Formatting pipeline for code generation training datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(slots=True)
class InstructionExample:
    """A training row in instruction format."""

    instruction: str
    context: str
    response: str

    def model_dump(self) -> dict[str, str]:
        return {
            "instruction": self.instruction,
            "context": self.context,
            "response": self.response,
        }


def normalize_example(example: dict[str, str]) -> InstructionExample:
    """Normalize a raw example into the target instruction format."""

    return InstructionExample(
        instruction=example.get("instruction") or example.get("prompt") or "",
        context=example.get("context") or example.get("reference") or "",
        response=example.get("response") or example.get("solution") or example.get("code") or "",
    )


def format_examples(examples: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Convert raw dataset rows into the final instruction/context/response schema."""

    return [normalize_example(example).model_dump() for example in examples]


def load_jsonl_examples(path: Path) -> list[dict[str, str]]:
    """Load a JSONL file if present, otherwise return an empty list."""

    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fallback_training_samples() -> list[dict[str, str]]:
    """Return bundled training rows when a real dataset is unavailable."""

    return [
        {
            "instruction": "Build an async FastAPI endpoint with PostgreSQL access.",
            "context": "Use SQLAlchemy, Pydantic, and clean architecture principles.",
            "response": "Create router, service, and repository layers with async database sessions.",
        },
        {
            "instruction": "Write a QLoRA training script for Qwen2.5-Coder-7B-Instruct.",
            "context": "Use PEFT, TRL, and a local sample dataset fallback.",
            "response": "Configure dataset loading, LoRA adapters, and a trainer loop with checkpoints.",
        },
    ]
