"""Lightweight inference script for adapter-backed generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from inference.generation.mock_generator import generate_mock_code_response
from inference.prompt_builder.builder import QwenPromptPackage


@dataclass(slots=True)
class InferenceResult:
    """A structured inference output."""

    prompt: str
    response: str
    model_name: str


def run_inference(prompt_package: QwenPromptPackage, model_name: str = "Qwen2.5-Coder-7B-Instruct") -> dict[str, str]:
    """Produce a deterministic local response from a prompt package."""

    result = InferenceResult(
        prompt=prompt_package.formatted_prompt,
        response=generate_mock_code_response(prompt_package),
        model_name=model_name,
    )
    return asdict(result)


if __name__ == "__main__":
    from graph.ingestion.loader import load_graph_repository
    from inference.prompt_builder.builder import build_prompt_package
    from inference.retrieval.pipeline import retrieve_relevant_concepts
    import json

    prompt = "Build an async FastAPI backend using PostgreSQL"
    graph_repository = load_graph_repository()
    retrieval_result = retrieve_relevant_concepts(prompt, graph_repository)
    package = build_prompt_package(prompt, retrieval_result)
    print(json.dumps(run_inference(package), indent=2, sort_keys=True))
