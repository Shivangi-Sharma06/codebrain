from __future__ import annotations

from graph.ingestion.loader import load_graph_repository
from inference.prompt_builder.builder import build_prompt_package
from inference.retrieval.pipeline import retrieve_relevant_concepts


def test_prompt_package_contains_expected_sections() -> None:
    repository = load_graph_repository()
    retrieval_result = retrieve_relevant_concepts("Build an async FastAPI backend using PostgreSQL", repository)
    prompt_package = build_prompt_package("Build an async FastAPI backend using PostgreSQL", retrieval_result)
    assert "<|im_start|>system" in prompt_package.formatted_prompt
    assert "Instruction:" in prompt_package.formatted_prompt
    assert "Context:" in prompt_package.formatted_prompt
    assert "Constraints:" in prompt_package.formatted_prompt
