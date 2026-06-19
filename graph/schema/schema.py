"""Canonical graph schema definitions for the CodeBrain knowledge graph."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class NodeType(str, Enum):
    """Supported node categories in the knowledge graph."""

    LANGUAGE = "Language"
    FRAMEWORK = "Framework"
    LIBRARY = "Library"
    DATABASE = "Database"
    ALGORITHM = "Algorithm"
    DATA_STRUCTURE = "DataStructure"
    PATTERN = "Pattern"
    PROTOCOL = "Protocol"
    DEVOPS_TOOL = "DevOpsTool"


class RelationshipType(str, Enum):
    """Supported semantic relationships between graph nodes."""

    USES = "USES"
    SUPPORTS = "SUPPORTS"
    INTEGRATES_WITH = "INTEGRATES_WITH"
    IMPLEMENTS = "IMPLEMENTS"
    REQUIRES = "REQUIRES"
    OPTIMIZED_FOR = "OPTIMIZED_FOR"


class GraphNode(BaseModel):
    """A semantic node in the CodeBrain graph."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    type: NodeType
    description: str = Field(default="")
    aliases: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    """A typed directed edge in the CodeBrain graph."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    relation: RelationshipType
    weight: float = Field(default=1.0, ge=0.0)


class GraphSchema(BaseModel):
    """Schema metadata and renderable graph definition."""

    name: str = "CodeBrain Knowledge Graph"
    node_types: list[NodeType]
    relationship_types: list[RelationshipType]
    nodes: list[GraphNode]
    edges: list[GraphEdge]


DEFAULT_SCHEMA = GraphSchema(
    node_types=list(NodeType),
    relationship_types=list(RelationshipType),
    nodes=[],
    edges=[],
)


def schema_markdown() -> str:
    """Render the schema as human-readable markdown for documentation."""

    lines = ["# CodeBrain Graph Schema", ""]
    lines.append("## Node Types")
    for node_type in NodeType:
        lines.append(f"- {node_type.value}")
    lines.append("")
    lines.append("## Relationship Types")
    for relationship_type in RelationshipType:
        lines.append(f"- {relationship_type.value}")
    return "\n".join(lines)


def schema_path() -> Path:
    """Return the on-disk location for the schema documentation."""

    return Path(__file__).resolve().with_name("schema.md")


def relationship_template() -> Literal[
    "USES", "SUPPORTS", "INTEGRATES_WITH", "IMPLEMENTS", "REQUIRES", "OPTIMIZED_FOR"
]:
    """Provide a relationship sample used by the docs generator."""

    return "USES"
