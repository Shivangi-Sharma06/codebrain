"""Load and validate graph data from local JSON or a future Neo4j source."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from graph.schema.schema import GraphEdge, GraphNode, GraphSchema


@dataclass(slots=True)
class GraphRepository:
    """An in-memory graph repository used by retrieval and tests."""

    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> "GraphRepository":
        """Build a repository from a JSON payload."""

        nodes = [GraphNode.model_validate(node) for node in payload.get("nodes", [])]
        edges = [GraphEdge.model_validate(edge) for edge in payload.get("edges", [])]
        return cls(nodes=nodes, edges=edges)

    @property
    def schema(self) -> GraphSchema:
        """Return a schema snapshot for documentation and checks."""

        return GraphSchema(
            nodes=self.nodes,
            edges=self.edges,
            node_types=[],
            relationship_types=[],
        )

    def node_by_id(self, node_id: str) -> GraphNode | None:
        """Find a node by identifier."""

        return next((node for node in self.nodes if node.id == node_id), None)

    def search_nodes(self, query_terms: Iterable[str]) -> list[GraphNode]:
        """Return nodes matching one or more search terms."""

        normalized_terms = {term.lower() for term in query_terms if term}
        matches: list[GraphNode] = []
        for node in self.nodes:
            haystack = " ".join([node.name, node.description, *node.aliases]).lower()
            if any(term in haystack for term in normalized_terms):
                matches.append(node)
        return matches

    def edges_from(self, node_ids: Sequence[str]) -> list[GraphEdge]:
        """Return edges connected to any of the supplied node identifiers."""

        node_id_set = set(node_ids)
        return [edge for edge in self.edges if edge.source in node_id_set or edge.target in node_id_set]

    def neighborhood(self, node_ids: Sequence[str]) -> list[GraphNode]:
        """Return nodes in the one-hop neighborhood of the supplied identifiers."""

        related_ids = set(node_ids)
        for edge in self.edges_from(node_ids):
            related_ids.add(edge.source)
            related_ids.add(edge.target)
        return [node for node in self.nodes if node.id in related_ids]


def mock_graph_path() -> Path:
    """Return the default bundled graph location."""

    return Path(__file__).resolve().parents[1] / "mock_graph.json"


@lru_cache(maxsize=1)
def load_graph_repository(graph_path: Path | None = None) -> GraphRepository:
    """Load and cache the local mock graph repository."""

    resolved_path = graph_path or mock_graph_path()
    with resolved_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return GraphRepository.from_payload(payload)
