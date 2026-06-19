"""Intent analysis and retrieval orchestration for the CodeBrain flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from graph.ingestion.loader import GraphRepository
from graph.queries.retrieve import QueryResult, retrieve_graph_concepts
from graph.schema.schema import GraphEdge, GraphNode


INTENT_KEYWORDS: dict[str, set[str]] = {
    "backend_generation": {"api", "backend", "fastapi", "rest", "postgres", "database", "async"},
    "ml_finetuning": {"train", "fine-tune", "finetune", "adapter", "qlora", "peft", "trl"},
    "evaluation": {"evaluate", "metric", "benchmark", "humaneval", "mbpp", "pass@1"},
    "graph_retrieval": {"graph", "knowledge", "retrieval", "neo4j", "concept"},
    "data_pipeline": {"dataset", "format", "load", "prepare", "sample"},
}


@dataclass(slots=True)
class RetrievedConcept:
    """A ranked concept with an associated retrieval score."""

    id: str
    name: str
    type: str
    score: float
    description: str


@dataclass(slots=True)
class RetrievedContext:
    """The normalized context returned by the retrieval layer."""

    prompt: str
    intent: str
    entities: list[str]
    concepts: list[RetrievedConcept]
    edges: list[GraphEdge] = field(default_factory=list)
    raw_query: str = ""


@dataclass(slots=True)
class PromptContext:
    """Context bundle consumed by the prompt builder and generator."""

    instruction: str
    context: str
    constraints: str
    raw_prompt: str

    def model_dump(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""

        return {
            "instruction": self.instruction,
            "context": self.context,
            "constraints": self.constraints,
            "raw_prompt": self.raw_prompt,
        }


def detect_intent(prompt: str) -> str:
    """Classify the user's request into a coarse retrieval intent."""

    lowered = prompt.lower()
    intent_scores: dict[str, int] = {intent: 0 for intent in INTENT_KEYWORDS}
    for intent, keywords in INTENT_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lowered:
                intent_scores[intent] += 1
    return max(intent_scores, key=lambda intent: (intent_scores[intent], intent))


def extract_entities(prompt: str, graph_repository: GraphRepository | None = None) -> list[str]:
    """Extract graph-aligned entities from free-form text."""

    repository = graph_repository
    if repository is None:
        from graph.ingestion.loader import load_graph_repository

        repository = load_graph_repository()
    lowered = prompt.lower()
    entities: list[str] = []
    for node in repository.nodes:
        names = [node.name, *node.aliases]
        if any(name.lower() in lowered for name in names):
            entities.append(node.name)
    return list(dict.fromkeys(entities))


def _rank_concepts(query_result: QueryResult, prompt: str) -> list[RetrievedConcept]:
    lowered = prompt.lower()
    concepts: list[RetrievedConcept] = []
    for node in query_result.nodes:
        score = 1.0
        if node.name.lower() in lowered:
            score += 2.5
        if any(term in node.description.lower() for term in query_result.query_terms):
            score += 1.0
        concepts.append(
            RetrievedConcept(
                id=node.id,
                name=node.name,
                type=node.type.value,
                score=score,
                description=node.description,
            )
        )
    return sorted(concepts, key=lambda concept: (concept.score, concept.name), reverse=True)


def retrieve_relevant_concepts(
    prompt: str,
    graph_repository: GraphRepository | None = None,
    limit: int = 8,
) -> RetrievedContext:
    """Run intent detection, entity extraction, and graph retrieval."""

    repository = graph_repository
    if repository is None:
        from graph.ingestion.loader import load_graph_repository

        repository = load_graph_repository()
    intent = detect_intent(prompt)
    entities = extract_entities(prompt, repository)
    query_terms = entities or prompt.split()
    query_result = retrieve_graph_concepts(query_terms, repository, limit=limit)
    concepts = _rank_concepts(query_result, prompt)
    return RetrievedContext(
        prompt=prompt,
        intent=intent,
        entities=entities,
        concepts=concepts,
        edges=query_result.edges,
        raw_query=query_result.query,
    )


def build_context(prompt: str, retrieval_result: RetrievedContext) -> PromptContext:
    """Format retrieval output into the prompt structure expected by the generator."""

    instruction = (
        f"Generate production-quality code for the request: {prompt}. "
        f"Use the retrieved graph context and keep the solution aligned with the detected intent '{retrieval_result.intent}'."
    )
    concept_lines = [
        f"- {concept.name} ({concept.type}, score={concept.score:.1f}): {concept.description}"
        for concept in retrieval_result.concepts[:6]
    ]
    relationship_lines = [
        f"- {edge.source} {edge.relation.value} {edge.target}" for edge in retrieval_result.edges[:8]
    ]
    context_lines = [
        "Retrieved concepts:",
        *concept_lines,
        "",
        "Relevant relationships:",
        *relationship_lines,
    ]
    constraints = (
        "Prefer clean architecture, explicit types, deterministic behavior, and local mock-data fallbacks. "
        "If real services are unavailable, return runnable code that simulates the pipeline.")
    return PromptContext(
        instruction=instruction,
        context="\n".join(context_lines).strip(),
        constraints=constraints,
        raw_prompt=prompt,
    )


def concept_names(retrieval_result: RetrievedContext) -> list[str]:
    """Return the human-readable concept names from a retrieval result."""

    return [concept.name for concept in retrieval_result.concepts]
