"""FastAPI application for the CodeBrain demo service."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from graph.ingestion.loader import load_graph_repository
from inference.generation.mock_generator import generate_mock_code_response
from inference.prompt_builder.builder import build_prompt_package
from inference.retrieval.pipeline import build_context, retrieve_relevant_concepts


class GenerateRequest(BaseModel):
    """Payload for the generation endpoint."""

    prompt: str = Field(min_length=1)


class RetrieveRequest(BaseModel):
    """Payload for the retrieval endpoint."""

    prompt: str = Field(min_length=1)


def create_app() -> FastAPI:
    """Create the FastAPI app with all endpoints wired up."""

    app = FastAPI(title="CodeBrain", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/retrieve")
    def retrieve(payload: RetrieveRequest) -> dict[str, Any]:
        graph_repository = load_graph_repository()
        retrieval_result = retrieve_relevant_concepts(payload.prompt, graph_repository=graph_repository)
        context = build_context(payload.prompt, retrieval_result)
        return {
            "prompt": payload.prompt,
            "intent": retrieval_result.intent,
            "entities": retrieval_result.entities,
            "concepts": [asdict(concept) for concept in retrieval_result.concepts],
            "context": context.model_dump(),
        }

    @app.post("/generate")
    def generate(payload: GenerateRequest) -> dict[str, Any]:
        graph_repository = load_graph_repository()
        retrieval_result = retrieve_relevant_concepts(payload.prompt, graph_repository=graph_repository)
        prompt_package = build_prompt_package(payload.prompt, retrieval_result)
        response = generate_mock_code_response(prompt_package)
        return {
            "prompt": payload.prompt,
            "intent": retrieval_result.intent,
            "retrieved_concepts": [asdict(concept) for concept in retrieval_result.concepts],
            "prompt_package": prompt_package.model_dump(),
            "response": response,
        }

    return app


app = create_app()
