"""QLoRA training configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class QLoRAConfig:
    """Externalized training configuration."""

    model_name: str = "Qwen2.5-Coder-7B-Instruct"
    output_dir: str = "models/qlora"
    learning_rate: float = 2e-4
    batch_size: int = 2
    num_train_epochs: int = 1
    max_steps: int = 10
    dataset_root: str = "data/samples"


def load_config(path: Path | None = None) -> QLoRAConfig:
    """Load a YAML config file or return defaults."""

    if path is None or not path.exists():
        return QLoRAConfig()
    raw_config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    training = raw_config.get("training", raw_config)
    return QLoRAConfig(
        model_name=training.get("model_name", QLoRAConfig.model_name),
        output_dir=training.get("output_dir", QLoRAConfig.output_dir),
        learning_rate=float(training.get("learning_rate", QLoRAConfig.learning_rate)),
        batch_size=int(training.get("batch_size", QLoRAConfig.batch_size)),
        num_train_epochs=int(training.get("num_train_epochs", QLoRAConfig.num_train_epochs)),
        max_steps=int(training.get("max_steps", QLoRAConfig.max_steps)),
        dataset_root=training.get("dataset_root", QLoRAConfig.dataset_root),
    )
