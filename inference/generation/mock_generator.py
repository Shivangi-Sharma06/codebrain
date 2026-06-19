"""Deterministic mock generation so the full pipeline runs offline."""

from __future__ import annotations

from inference.prompt_builder.builder import QwenPromptPackage


def _infer_focus(prompt: str) -> str:
    lowered = prompt.lower()
    if "fastapi" in lowered and "postgres" in lowered:
        return "backend"
    if "qlora" in lowered or "fine-tune" in lowered:
        return "training"
    if "evaluate" in lowered or "benchmark" in lowered:
        return "evaluation"
    return "general"


def generate_mock_code_response(prompt_package: QwenPromptPackage) -> str:
    """Synthesize a structured answer that mirrors a code model output."""

    focus = _infer_focus(prompt_package.instruction + " " + prompt_package.context)
    if focus == "backend":
        return "\n".join(
            [
                "from fastapi import FastAPI",
                "from pydantic import BaseModel",
                "",
                "app = FastAPI(title=\"CodeBrain Demo\")",
                "",
                "class Item(BaseModel):",
                "    name: str",
                "    description: str | None = None",
                "",
                "@app.get(\"/health\")",
                "async def health() -> dict[str, str]:",
                "    return {\"status\": \"ok\"}",
                "",
                "@app.post(\"/items\")",
                "async def create_item(item: Item) -> dict[str, object]:",
                "    return {\"item\": item.model_dump(), \"storage\": \"postgresql\", \"mode\": \"async\"}",
            ]
        )
    if focus == "training":
        return """from peft import LoraConfig

training_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type=\"CAUSAL_LM\")
"""
    if focus == "evaluation":
        return """def pass_at_1(prediction: str, reference: str) -> float:
    return float(prediction.strip() == reference.strip())
"""
    return (
        "The prompt package is ready for model inference. "
        f"Instruction={prompt_package.instruction[:120]!r}. "
        "Use the retrieved concepts to continue code synthesis."
    )
