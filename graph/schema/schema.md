# CodeBrain Graph Schema

The CodeBrain knowledge graph is intentionally compact in shape but rich in semantics so it can power retrieval before a real Neo4j instance or production corpus is available.

## Node Types

- Language
- Framework
- Library
- Database
- Algorithm
- DataStructure
- Pattern
- Protocol
- DevOpsTool

## Relationship Types

- USES
- SUPPORTS
- INTEGRATES_WITH
- IMPLEMENTS
- REQUIRES
- OPTIMIZED_FOR

## Design Notes

The schema is designed for incremental migration:

- The local JSON graph mirrors the shape of a Neo4j-backed graph.
- Nodes use stable identifiers so they can be re-ingested later without renaming dependent code.
- Edge relations are intentionally narrow and typed so retrieval can be rewritten against Cypher without changing the public API.
