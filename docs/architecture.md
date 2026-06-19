# CodeBrain Architecture

```mermaid
flowchart LR
  A[User Prompt] --> B[Intent Analysis]
  B --> C[Graph Retrieval]
  C --> D[Prompt Augmentation]
  D --> E[Code Generation]
  E --> F[Evaluation]
```

The repository is designed so the retrieval layer works immediately from a local mock graph while the same public API can later be pointed at Neo4j and real datasets.

## Deployment Shape

- Local development runs against mock graph data and bundled sample benchmarks.
- Future Neo4j deployment can reuse the same query builder contract.
- QLoRA scripts are structured around external YAML config and graceful sample-data fallback.
# CodeBrain Architecture

## Flow

```mermaid
flowchart LR
  A[User Prompt] --> B[Intent Analysis]
  B --> C[Graph Retrieval]
  C --> D[Prompt Augmentation]
  D --> E[Code Generation]
  E --> F[Evaluation]
```

## Components

- `api/` exposes the demo surface for retrieval and generation.
- `graph/` contains the schema, local mock graph, and retrieval query layer.
- `inference/` coordinates intent detection, entity extraction, prompt building, and generation.
- `training/` formats datasets and hosts the QLoRA workflow.
- `evaluation/` bundles benchmark loaders and offline metrics.

## Deployment Strategy

The repository is intentionally dual-mode:

- Local mode uses `graph/mock_graph.json` and sample benchmark files.
- Production mode can swap the graph repository implementation for Neo4j and replace the mock generator with a tuned Qwen2.5-Coder checkpoint.

## DGX Readiness

When a DGX environment is available, the training scripts can be pointed at larger datasets and a real model checkpoint without changing the public interfaces. The repo keeps training configuration in YAML so hardware-specific batch sizing and accumulation settings can be adjusted independently of code.
