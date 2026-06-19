"""Convert raw dataset rows into instruction tuning examples."""

from __future__ import annotations

from dataclasses import asdict

from training.formatting.loaders import TrainingExample


def format_example(example: TrainingExample) -> dict[str, str]:
    """Format a single example into the repository's canonical structure."""

    return {
        "instruction": example.instruction.strip(),
        "context": example.context.strip(),
        "response": example.response.strip(),
    }


def format_examples(examples: list[TrainingExample]) -> list[dict[str, str]]:
    """Format a batch of examples for training or evaluation."""

    return [format_example(example) for example in examples]


def to_chat_transcript(example: TrainingExample) -> str:
    """Serialize an example into a chat-style transcript for instruction tuning."""

    payload = asdict(example)
    return "\n".join(
        [
            "<|im_start|>user",
            f"Instruction: {payload['instruction']}",
            f"Context: {payload['context']}",
            "<|im_end|>",
            "<|im_start|>assistant",
            payload["response"],
            "<|im_end|>",
        ]
    )
