"""Retrieval helpers that can run locally today and target Neo4j later."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from graph.ingestion.loader import GraphRepository, load_graph_repository, mock_graph_path
from graph.schema.schema import GraphEdge, GraphNode, RelationshipType


@dataclass(slots=True)
class QueryResult:
    """A local graph retrieval result."""

    nodes: list[GraphNode]
    edges: list[GraphEdge]
    query_terms: list[str]
    query: str


def build_cypher_query(entity_names: Iterable[str]) -> str:
    """Build a Cypher query that mirrors the local retrieval behavior."""

    terms = [name.replace("'", "\\'") for name in entity_names]
    quoted_terms = ", ".join(f"'{term}'" for term in terms)
    return (
        "MATCH (n) "
        f"WHERE toLower(n.name) IN [{quoted_terms}] OR any(alias IN n.aliases WHERE toLower(alias) IN [{quoted_terms}]) "
        "OPTIONAL MATCH (n)-[r]->(m) RETURN n, r, m"
    )


def _score_node(node: GraphNode, query_terms: Iterable[str]) -> float:
    haystack = " ".join([node.name, node.description, *node.aliases]).lower()
    score = 0.0
    for term in query_terms:
        lowered = term.lower()
        if lowered and lowered in haystack:
            score += 2.0
        if lowered == node.name.lower():
            score += 3.0
    return score


def _expand_neighborhood(repository: GraphRepository, seeds: list[GraphNode]) -> tuple[list[GraphNode], list[GraphEdge]]:
    seed_ids = [node.id for node in seeds]
    return repository.neighborhood(seed_ids), repository.edges_from(seed_ids)


def retrieve_graph_concepts(
    query_terms: Iterable[str],
    graph_repository: GraphRepository | None = None,
    limit: int = 10,
) -> QueryResult:
    """Retrieve the highest-value graph concepts for the supplied terms."""

    repository = graph_repository or load_graph_repository()
    scored_nodes = sorted(
        repository.nodes,
        key=lambda node: (_score_node(node, query_terms), node.name.lower()),
        reverse=True,
    )
    seeded_nodes = [node for node in scored_nodes if _score_node(node, query_terms) > 0][:limit]
    if not seeded_nodes:
        seeded_nodes = repository.search_nodes(query_terms)[:limit]
    neighborhood_nodes, neighborhood_edges = _expand_neighborhood(repository, seeded_nodes)
    query = build_cypher_query(node.name for node in seeded_nodes)
    return QueryResult(
        nodes=neighborhood_nodes[:limit],
        edges=neighborhood_edges[:limit],
        query_terms=list(query_terms),
        query=query,
    )


def retrieve_mock_graph_path() -> Path:
    """Expose the bundled graph path for tests and documentation."""

    return mock_graph_path()


def supports_relation(edge: GraphEdge) -> bool:
    """Check whether a relation is one of the graph's core semantics."""

    return edge.relation in {
        RelationshipType.USES,
        RelationshipType.SUPPORTS,
        RelationshipType.INTEGRATES_WITH,
        RelationshipType.IMPLEMENTS,
        RelationshipType.REQUIRES,
        RelationshipType.OPTIMIZED_FOR,
    }
