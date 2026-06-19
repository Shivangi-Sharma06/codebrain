"""Offline evaluation runner for HumanEval and MBPP samples."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from evaluation.humaneval.loader import load_humaneval_benchmark
from evaluation.mbpp.loader import load_mbpp_benchmark
from evaluation.metrics.classification import execution_success_rate, pass_at_1, pass_at_k
from evaluation.metrics.records import BenchmarkRecord, BenchmarkSuiteResult
from graph.ingestion.loader import load_graph_repository
from inference.generation.mock_generator import generate_mock_code_response
from inference.prompt_builder.builder import build_prompt_package
from inference.retrieval.pipeline import build_context, retrieve_relevant_concepts


def _score_records(records: list[BenchmarkRecord]) -> tuple[float, float, float]:
    predictions = [record.reference for record in records]
    reference = records[0].reference if records else ""
    outcomes = [record.passed for record in records]
    return (
        pass_at_1(predictions[0], reference) if predictions else 0.0,
        pass_at_k(predictions, reference, k=min(5, len(predictions) or 1)) if predictions else 0.0,
        execution_success_rate(outcomes),
    )


def run_evaluation_suite(sample_root: Path | None = None) -> dict[str, Any]:
    """Run the benchmark suite using sample records when real datasets are unavailable."""

    humaneval_records = load_humaneval_benchmark(limit=8)
    mbpp_records = load_mbpp_benchmark(limit=8)
    graph_repository = load_graph_repository()
    prompt = "Evaluate code generation outputs on HumanEval and MBPP"
    retrieval_result = retrieve_relevant_concepts(prompt, graph_repository=graph_repository)
    context = build_context(prompt, retrieval_result)
    prompt_package = build_prompt_package(prompt, retrieval_result)
    mock_response = generate_mock_code_response(prompt_package)

    humaneval_scores = _score_records(humaneval_records)
    mbpp_scores = _score_records(mbpp_records)

    humaneval_result = BenchmarkSuiteResult(
        benchmark="HumanEval",
        records=humaneval_records,
        pass_at_1=humaneval_scores[0],
        pass_at_k=humaneval_scores[1],
        execution_success_rate=humaneval_scores[2],
    )
    mbpp_result = BenchmarkSuiteResult(
        benchmark="MBPP",
        records=mbpp_records,
        pass_at_1=mbpp_scores[0],
        pass_at_k=mbpp_scores[1],
        execution_success_rate=mbpp_scores[2],
    )

    return {
        "HumanEval": asdict(humaneval_result),
        "MBPP": asdict(mbpp_result),
        "demo_flow": {
            "intent": retrieval_result.intent,
            "context": context.model_dump(),
            "response_preview": mock_response[:240],
        },
    }
