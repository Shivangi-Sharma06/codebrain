from __future__ import annotations

from graph.ingestion.loader import load_graph_repository
from inference.retrieval.pipeline import build_context, detect_intent, extract_entities, retrieve_relevant_concepts


def test_detect_intent_prefers_backend_generation() -> None:
    assert detect_intent("Build an async FastAPI backend using PostgreSQL") == "backend_generation"


def test_extract_entities_finds_graph_concepts() -> None:
    repository = load_graph_repository()
    entities = extract_entities("Use FastAPI with PostgreSQL and SQLAlchemy", repository)
    assert "FastAPI" in entities
    assert "PostgreSQL" in entities


def test_retrieve_relevant_concepts_returns_context() -> None:
    repository = load_graph_repository()
    retrieval_result = retrieve_relevant_concepts("Build an async FastAPI backend using PostgreSQL", repository)
    context = build_context("Build an async FastAPI backend using PostgreSQL", retrieval_result)
    assert retrieval_result.concepts
    assert "FastAPI" in context.context or "SQLAlchemy" in context.context
