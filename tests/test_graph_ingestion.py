from __future__ import annotations

from graph.ingestion.loader import load_graph_repository


def test_mock_graph_contains_expected_scale() -> None:
    repository = load_graph_repository()
    assert len(repository.nodes) >= 50
    assert len(repository.edges) >= 50


def test_mock_graph_contains_required_relationships() -> None:
    repository = load_graph_repository()
    relations = {edge.relation.value for edge in repository.edges}
    assert {"USES", "SUPPORTS", "INTEGRATES_WITH", "IMPLEMENTS", "REQUIRES", "OPTIMIZED_FOR"}.issubset(relations)
