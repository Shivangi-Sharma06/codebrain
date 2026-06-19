from __future__ import annotations

from training.formatting.formatter import format_example, format_examples, to_chat_transcript
from training.formatting.loaders import TrainingExample, load_training_examples


def test_formatter_shapes_examples() -> None:
    example = TrainingExample(instruction="Do thing", context="With context", response="result")
    formatted = format_example(example)
    assert formatted == {"instruction": "Do thing", "context": "With context", "response": "result"}


def test_loader_returns_sample_examples() -> None:
    examples = load_training_examples("samples", limit=3)
    assert examples
    assert len(format_examples(examples)) == len(examples)
    assert "<|im_start|>user" in to_chat_transcript(examples[0])
