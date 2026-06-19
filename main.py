"""Typer CLI for the CodeBrain research project."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer

from evaluation.runner import run_evaluation_suite
from graph.ingestion.loader import load_graph_repository
from inference.generation.mock_generator import generate_mock_code_response
from inference.prompt_builder.builder import build_prompt_package
from inference.retrieval.pipeline import build_context, retrieve_relevant_concepts


app = typer.Typer(add_completion=False, help="CodeBrain research workspace CLI")


@app.command()
def retrieve(prompt: str = "Build an async FastAPI backend using PostgreSQL") -> None:
    """Retrieve graph concepts for a prompt and print the contextual bundle."""

    graph_repository = load_graph_repository()
    retrieval_result = retrieve_relevant_concepts(prompt, graph_repository=graph_repository)
    context = build_context(prompt, retrieval_result)
    typer.echo(json.dumps(context.model_dump(), indent=2, sort_keys=True))


@app.command()
def evaluate() -> None:
    """Run the offline evaluation suite on bundled sample benchmarks."""

    result = run_evaluation_suite()
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def train() -> None:
    """Execute a dry-run QLoRA training workflow using sample data."""

    from training.qlora.train import run_training_pipeline

    result = run_training_pipeline()
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command()
def graph() -> None:
    """Inspect the mock knowledge graph and report its scale."""

    graph_repository = load_graph_repository()
    typer.echo(
        json.dumps(
            {
                "nodes": len(graph_repository.nodes),
                "edges": len(graph_repository.edges),
                "sample_nodes": [node.name for node in graph_repository.nodes[:8]],
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command()
def generate(prompt: str = "Build an async FastAPI backend using PostgreSQL") -> None:
    """Demonstrate retrieval, prompt building, and mock code generation."""

    graph_repository = load_graph_repository()
    retrieval_result = retrieve_relevant_concepts(prompt, graph_repository=graph_repository)
    prompt_package = build_prompt_package(prompt, retrieval_result)
    response = generate_mock_code_response(prompt_package)
    typer.echo(
        json.dumps(
            {
                "intent": retrieval_result.intent,
                "retrieved_concepts": [asdict(concept) for concept in retrieval_result.concepts],
                "prompt": prompt_package.model_dump(),
                "response": response,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    app()
