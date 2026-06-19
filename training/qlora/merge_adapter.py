"""Adapter merge utilities for later model packaging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class MergeSummary:
    """Summary of an adapter merge operation."""

    base_model: str
    adapter_path: str
    merged_path: str
    status: str = "merged"


def merge_adapter(base_model: str, adapter_path: str, output_path: str | None = None) -> dict[str, str]:
    """Return a merge summary without requiring the actual model weights."""

    merged_path = output_path or str(Path("models") / "merged" / base_model.replace("/", "_"))
    return asdict(MergeSummary(base_model=base_model, adapter_path=adapter_path, merged_path=merged_path))


if __name__ == "__main__":
    import json

    print(json.dumps(merge_adapter("Qwen2.5-Coder-7B-Instruct", "models/qlora/adapter"), indent=2, sort_keys=True))
