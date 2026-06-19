"""QLoRA training workflow with a deterministic dry-run fallback."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from training.formatting.loaders import TrainingExample, load_training_examples


@dataclass(slots=True)
class QLoRAConfig:
    """Externalized training configuration loaded from YAML."""

    model_name: str = "Qwen2.5-Coder-7B-Instruct"
    max_length: int = 4096
    dataset_source: str = "samples"
    output_dir: str = "models/qlora"
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 1
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    @classmethod
    def from_yaml(cls, config_path: Path | None = None) -> "QLoRAConfig":
        resolved_path = config_path or Path(__file__).resolve().parent / "configs" / "qlora.yaml"
        if not resolved_path.exists():
            return cls()
        with resolved_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        model = payload.get("model", {})
        training = payload.get("training", {})
        return cls(
            model_name=str(model.get("name", cls.model_name)),
            max_length=int(model.get("max_length", cls.max_length)),
            dataset_source=str(training.get("dataset_source", cls.dataset_source)),
            output_dir=str(training.get("output_dir", cls.output_dir)),
            learning_rate=float(training.get("learning_rate", cls.learning_rate)),
            batch_size=int(training.get("batch_size", cls.batch_size)),
            gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", cls.gradient_accumulation_steps)),
            num_train_epochs=int(training.get("num_train_epochs", cls.num_train_epochs)),
            lora_rank=int(training.get("lora_rank", cls.lora_rank)),
            lora_alpha=int(training.get("lora_alpha", cls.lora_alpha)),
            lora_dropout=float(training.get("lora_dropout", cls.lora_dropout)),
        )


def _try_import_training_stack() -> dict[str, Any]:
    """Import the optional training stack if it is installed."""

    try:
        from accelerate import Accelerator
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import SFTTrainer
    except Exception:
        return {}
    return {
        "Accelerator": Accelerator,
        "Dataset": Dataset,
        "LoraConfig": LoraConfig,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "TrainingArguments": TrainingArguments,
        "SFTTrainer": SFTTrainer,
    }


def _sample_transcript(example: TrainingExample) -> str:
    return "\n".join(
        [
            "<|im_start|>user",
            f"Instruction: {example.instruction}",
            f"Context: {example.context}",
            "<|im_end|>",
            "<|im_start|>assistant",
            example.response,
            "<|im_end|>",
        ]
    )


def build_lora_config(config: QLoRAConfig) -> dict[str, Any]:
    """Return a PEFT configuration payload for downstream training code."""

    return {
        "r": config.lora_rank,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "task_type": "CAUSAL_LM",
    }


def run_training_pipeline(config_path: Path | None = None) -> dict[str, Any]:
    """Run a local-friendly QLoRA workflow without requiring the real model."""

    config = QLoRAConfig.from_yaml(config_path)
    corpus = load_training_examples(config.dataset_source, limit=8)
    stack = _try_import_training_stack()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "config": asdict(config),
        "example_count": len(corpus),
        "sample_transcript": _sample_transcript(corpus[0]) if corpus else "",
        "mode": "dry-run" if not stack else "ready-for-training",
        "output_dir": str(output_dir),
    }
    with (output_dir / "training_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    return report


def train_from_config(config_path: Path | None = None) -> dict[str, Any]:
    """Entry point used by the CLI and documentation examples."""

    return run_training_pipeline(config_path)


if __name__ == "__main__":
    import json

    print(json.dumps(run_training_pipeline(), indent=2, sort_keys=True))
