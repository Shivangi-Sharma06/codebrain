# CodeBrain

CodeBrain is a GraphRAG-powered code generation research project that demonstrates a complete offline-friendly architecture:

User Prompt -> Intent Analysis -> Graph Retrieval -> Prompt Augmentation -> Code Generation -> Evaluation

The repository is intentionally usable before real datasets or Neo4j are connected. The local mock graph, bundled benchmark samples, and deterministic generator keep the whole flow runnable on a laptop.

## Architecture

```mermaid
flowchart LR
  A[User Prompt] --> B[Intent Analysis]
  B --> C[Mock Graph Retrieval]
  C --> D[Prompt Builder]
  D --> E[Mock Code Generator]
  E --> F[Evaluation]
```

## Repository Layout

- `api/` FastAPI service with `/generate`, `/retrieve`, and `/health`.
- `graph/` schema, ingestion, queries, and mock knowledge graph data.
- `inference/` intent analysis, retrieval orchestration, prompt assembly, and mock generation.
- `training/` dataset formatting, QLoRA workflow, and configuration files.
- `evaluation/` HumanEval and MBPP loaders, records, metrics, and runner.
- `tests/` pytest suite covering retrieval, prompt building, graph ingestion, and dataset formatting.

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
python main.py graph
python main.py retrieve
python main.py generate
python main.py evaluate
python main.py train
```

To run the API:

```bash
uvicorn api.app:app --reload
```

## CLI Commands

- `python main.py retrieve` prints the graph retrieval context for a sample prompt.
- `python main.py evaluate` runs the offline benchmark suite.
- `python main.py train` performs a sample-data QLoRA dry run.
- `python main.py graph` reports the size of the bundled mock graph.

## Neo4j Setup

The retrieval layer currently reads from `graph/mock_graph.json`, but the query API is intentionally shaped like a Neo4j-backed retrieval service.

1. Create a Neo4j database and load the same node and relationship types defined in `graph/schema/schema.py`.
2. Replace the local loader in `graph/ingestion/loader.py` with a repository implementation backed by the Neo4j driver.
3. Keep the public retrieval functions unchanged so the API, CLI, and tests remain stable.

## Dataset Onboarding

The training pipeline accepts these input sources:

- CodeSearchNet
- MBPP
- HumanEval

If those datasets are not present, the pipeline falls back to sample rows in `data/samples/` and the in-memory examples embedded in the loaders.

To onboard a new dataset later, drop JSONL files into `data/raw/` or `data/samples/` and wire them into `training/formatting/loaders.py` without changing the public formatting contract.

## Training Workflow

The QLoRA workflow is organized around external YAML config:

- `training/configs/qlora.yaml`
- `configs/app.yaml`

The scripts in `training/qlora/` are designed to be dry-run safe when real model weights or large datasets are unavailable.

## Evaluation Workflow

Evaluation runs entirely offline by default.

- HumanEval samples are loaded from bundled examples when the dataset is absent.
- MBPP samples are loaded the same way.
- Metrics include `pass@1`, `pass@k`, and execution success rate.

## Future DGX Deployment

When moving to DGX or another GPU cluster:

1. Point `training/qlora/config.py` at the cluster output directory and the real dataset root.
2. Replace the mock generator with a Transformers-backed inference module.
3. Keep the retrieval and prompt package interfaces stable so the pipeline continues to work across environments.

## Testing

Run the test suite with:

```bash
pytest
```

The tests validate the retrieval pipeline, prompt builder, mock graph ingestion, and dataset formatting behavior using local fixtures.
# CodeBrain

CodeBrain is a GraphRAG-powered code generation research project that demonstrates a full retrieval-to-generation pipeline using a local mock knowledge graph today and Neo4j later with minimal code changes.

## Architecture

```mermaid
flowchart LR
  P[User Prompt] --> I[Intent Analysis]
  I --> R[Graph Retrieval]
  R --> A[Prompt Augmentation]
  A --> G[Code Generation]
  G --> E[Evaluation]
```

The full flow is implemented in the demo API and CLI:

- `POST /retrieve` returns the retrieved concepts and assembled context.
- `POST /generate` returns the retrieval bundle and a mock generated response.
- `python main.py retrieve` prints the retrieval bundle.
- `python main.py generate` shows the end-to-end pipeline.

## Repository Layout

- `graph/` holds the schema, local mock graph, and retrieval query abstraction.
- `inference/` contains intent detection, entity extraction, prompt assembly, and generation.
- `training/` contains dataset formatting and a YAML-driven QLoRA pipeline.
- `evaluation/` contains HumanEval and MBPP loaders plus offline metrics.
- `api/` exposes the FastAPI demo.
- `tests/` contains runnable Pytest coverage for the core offline behaviors.

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
python main.py graph
python main.py retrieve
python main.py evaluate
python main.py train
```

## FastAPI Demo

Run the service with:

```bash
uvicorn api.app:app --reload
```

Then call:

- `GET /health`
- `POST /retrieve` with `{"prompt": "Build an async FastAPI backend using PostgreSQL"}`
- `POST /generate` with the same prompt

## Dataset Onboarding

The formatting pipeline accepts CodeSearchNet, MBPP, and HumanEval records and falls back to bundled sample data when those datasets are unavailable.

To onboard real datasets later, drop them into `data/raw/` or point the loaders at the dataset source and keep the formatted output shape:

```json
{
  "instruction": "...",
  "context": "...",
  "response": "..."
}
```

## Neo4j Setup

The retrieval layer uses the local JSON graph by default. To switch to Neo4j later:

1. Load the nodes and edges into a Neo4j database using the schema in `graph/schema/schema.md`.
2. Replace the repository loader with a Neo4j-backed implementation that returns the same `GraphRepository` contract.
3. Keep the public retrieval functions unchanged so the API, CLI, and tests remain stable.

## Training Workflow

The QLoRA pipeline is driven by `training/qlora/configs/qlora.yaml` and uses sample data when the target datasets are absent. The dry-run path still validates dataset formatting and configuration loading.

## Evaluation Workflow

The evaluator runs on bundled HumanEval and MBPP samples and reports:

- `pass@1`
- `pass@k`
- `execution_success_rate`

## Future DGX Deployment

The repository is ready for large-scale training when compute becomes available:

- Swap the sample loaders for full dataset sources.
- Replace the mock generator with a loaded Qwen2.5-Coder checkpoint.
- Scale batch size and gradient accumulation in YAML.
- Keep the graph contract stable so Neo4j can be introduced without refactoring the API or CLI layers.
# codebrain
