"""Prompt assembly for Qwen2.5-Coder style generation."""

from __future__ import annotations

from dataclasses import dataclass

from inference.retrieval.pipeline import PromptContext, RetrievedContext, build_context


@dataclass(slots=True)
class QwenPromptPackage:
    """Structured prompt sections for Qwen2.5-Coder."""

    instruction: str
    context: str
    constraints: str
    formatted_prompt: str

    def model_dump(self) -> dict[str, str]:
        """Return a serializable prompt package."""

        return {
            "instruction": self.instruction,
            "context": self.context,
            "constraints": self.constraints,
            "formatted_prompt": self.formatted_prompt,
        }


def render_qwen_prompt(prompt_context: PromptContext) -> str:
    """Render a prompt string compatible with Qwen2.5-Coder instruction tuning."""

    return "\n".join(
        [
            "<|im_start|>system",
            "You are CodeBrain, a research-oriented code generation assistant.",
            "<|im_end|>",
            "<|im_start|>user",
            f"Instruction:\n{prompt_context.instruction}",
            "",
            f"Context:\n{prompt_context.context}",
            "",
            f"Constraints:\n{prompt_context.constraints}",
            "<|im_end|>",
            "<|im_start|>assistant",
        ]
    )


def build_prompt_package(prompt: str, retrieval_result: RetrievedContext) -> QwenPromptPackage:
    """Build the instruction/context/constraints bundle for generation."""

    prompt_context = build_context(prompt, retrieval_result)
    return QwenPromptPackage(
        instruction=prompt_context.instruction,
        context=prompt_context.context,
        constraints=prompt_context.constraints,
        formatted_prompt=render_qwen_prompt(prompt_context),
    )
