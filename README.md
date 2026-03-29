# ragwatch

`ragwatch` is a Python library for inspecting, debugging, and evaluating Retrieval Augmented Generation (RAG) pipelines.

It helps you look at the full path from query to retrieval to prompt to answer:

`query -> embedding -> retrieval -> chunks -> prompt -> LLM -> generated answer`

The package is designed as a lightweight, framework-agnostic toolkit that works with common duck-typed RAG components such as retrievers, vector stores, embedders, and LLM clients.

## Features

- Query tracing with query text, embedding shape, retrieved chunk details, and similarity scores
- Retrieval quality metrics: `precision@k`, `recall@k`, `MRR`, and `MAP`
- Retrieval issue detection for duplicate chunks, low-similarity chunks, irrelevant chunks, and chunk overlap
- Embedding distance helpers with cosine similarity and Euclidean distance
- Prompt visualization with `rich`
- Hallucination-risk estimation via grounding score analysis
- Structured `RAGReport` output with pretty console rendering and JSON export
- CLI support for analyzing serialized JSON run payloads

## Installation

```bash
pip install ragwatch
```

For local development from this repository:

```bash
pip install -e .
```

## Quick Start

```python
from ragwatch import RAGWatch


class DemoEmbedder:
    def embed(self, text: str) -> list[float]:
        return [float(len(text)), float(text.lower().count("gradient")), float(text.lower().count("loss"))]


class DemoRetriever:
    def retrieve(self, query: str, top_k: int = 5):
        return [
            {
                "id": "gd-1",
                "text": "Gradient descent is an optimization algorithm that iteratively minimizes a loss function.",
                "score": 0.91,
            },
            {
                "id": "gd-2",
                "text": "A learning rate controls how large each update step should be.",
                "score": 0.84,
            },
        ][:top_k]


class DemoLLM:
    def invoke(self, prompt: str) -> str:
        return "Gradient descent is an optimization method that updates parameters to minimize loss."


watch = RAGWatch()
report = watch.analyze(
    query="What is gradient descent?",
    retriever=DemoRetriever(),
    embedder=DemoEmbedder(),
    llm=DemoLLM(),
    relevant_chunk_ids=["gd-1", "gd-2"],
)

report.show()
print(report.to_json())
```

See `examples/basic_rag.py` for a runnable example.

## Main API

### `RAGWatch`

`RAGWatch` is the main entrypoint.

```python
from ragwatch import RAGWatch

watch = RAGWatch()
report = watch.analyze(query="What is gradient descent?", retriever=retriever, llm=llm, embedder=embedder)
```

Supported inputs are intentionally flexible:

- `retriever` may expose `retrieve()`, `get_relevant_documents()`, `invoke()`, or `search()`
- `vector_store` may expose `similarity_search_with_score()`, `search()`, `query()`, or `similarity_search()`
- `embedder` may expose `embed()`, `embed_query()`, `encode()`, or be directly callable
- `llm` may expose `invoke()`, `generate()`, `complete()`, or be directly callable

You can also bypass live integrations and analyze a pre-recorded run by passing:

- `retrieved_chunks`
- `similarity_scores`
- `query_embedding`
- `chunk_embeddings`
- `prompt`
- `answer`

### `RAGReport`

The returned `RAGReport` includes:

- `query`
- `retrieved_chunks`
- `similarity_scores`
- `retrieval_metrics`
- `grounding_score`
- `grounding_risk`
- `detected_issues`
- `answer`
- `prompt`
- `trace`

Methods:

- `show()` renders a rich console report
- `to_json()` returns a JSON string
- `to_dict()` returns a JSON-serializable dictionary

## Retrieval Metrics

The following retrieval metrics are available in `src/ragwatch/metrics.py`:

- `precision_at_k`
- `recall_at_k`
- `mean_reciprocal_rank`
- `mean_average_precision`

Embedding comparison helpers:

- `cosine_similarity`
- `euclidean_distance`

## CLI

The package installs a `ragwatch` command:

```bash
ragwatch analyze run.json
```

Example `run.json`:

```json
{
  "query": "What is gradient descent?",
  "retrieved_chunks": [
    {
      "id": "chunk-1",
      "text": "Gradient descent minimizes a loss function by taking iterative steps.",
      "score": 0.91
    },
    {
      "id": "chunk-2",
      "text": "The learning rate controls the step size of each update.",
      "score": 0.82
    }
  ],
  "answer": "Gradient descent is an optimization algorithm that updates parameters iteratively to reduce loss.",
  "relevant_chunk_ids": ["chunk-1", "chunk-2"]
}
```

## Project Layout

```text
src/ragwatch/
  __init__.py
  cli.py
  debugger.py
  generation.py
  metrics.py
  report.py
  retrieval.py
  tracer.py
tests/
  test_debugger.py
examples/
  basic_rag.py
```

## Current Status

The core package functionality requested for the initial version is implemented:

- Main `RAGWatch` orchestration
- Query tracing
- Retrieval analysis
- Embedding similarity helpers
- Prompt visualization
- Hallucination-risk scoring
- Rich report output
- CLI analysis path
- Basic unit tests
- Example usage

What is still worth noting:

- The current grounding score is a lightweight TF-IDF similarity heuristic, not a full factual verifier
- Integrations are duck-typed and intentionally generic, so behavior depends on the methods your retriever/vector store/LLM expose
- Local runtime verification in this repository still depends on installing the declared dependencies and `pytest` in your environment

## Development

Run tests locally with:

```bash
python -m pytest tests/test_debugger.py
```

If you are not installing the package in editable mode first, set the source path explicitly before running tests.
One simple option is:

```bash
pip install -e .
python -m pytest tests/test_debugger.py
```
