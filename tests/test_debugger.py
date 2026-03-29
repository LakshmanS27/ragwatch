"""Basic tests for the RAGWatch debugger workflow."""

from __future__ import annotations

import json

from ragwatch import RAGWatch
from ragwatch.metrics import (
    cosine_similarity,
    euclidean_distance,
    mean_average_precision,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)


class FakeEmbedder:
    def embed(self, text: str) -> list[float]:
        return [float(len(text)), float(sum(character.lower() in "aeiou" for character in text)), 1.0]


class FakeRetriever:
    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        return [
            {
                "id": "chunk-1",
                "text": "Gradient descent minimizes a loss function by taking iterative steps.",
                "score": 0.91,
            },
            {
                "id": "chunk-2",
                "text": "The learning rate controls the step size of each update.",
                "score": 0.82,
            },
            {
                "id": "chunk-3",
                "text": "Bananas are yellow.",
                "score": 0.08,
            },
        ][:top_k]


class FakeLLM:
    def invoke(self, prompt: str) -> str:
        return "Gradient descent is an optimization algorithm that iteratively updates parameters to reduce loss."


def test_metric_functions() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}

    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5
    assert round(mean_average_precision(retrieved, relevant), 4) == 0.5833
    assert round(cosine_similarity([1, 0], [1, 0]), 4) == 1.0
    assert round(euclidean_distance([0, 0], [3, 4]), 4) == 5.0


def test_analyze_returns_report_with_core_fields() -> None:
    watch = RAGWatch()
    report = watch.analyze(
        query="What is gradient descent?",
        retriever=FakeRetriever(),
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        relevant_chunk_ids=["chunk-1", "chunk-2"],
        top_k=3,
    )

    assert report.query == "What is gradient descent?"
    assert len(report.retrieved_chunks) == 3
    assert report.retrieval_metrics["precision@3"] == 2 / 3
    assert report.grounding_score >= 0.0
    assert report.grounding_risk in {"LOW", "MEDIUM", "HIGH"}
    assert "query" in json.loads(report.to_json())


def test_analyze_run_from_payload() -> None:
    payload = {
        "query": "What is gradient descent?",
        "retrieved_chunks": [
            {"id": "chunk-1", "text": "Gradient descent updates weights iteratively.", "score": 0.89},
            {"id": "chunk-2", "text": "It uses gradients to reduce the objective.", "score": 0.84},
        ],
        "answer": "Gradient descent is an optimization method that updates parameters using gradients.",
        "relevant_chunk_ids": ["chunk-1"],
    }

    report = RAGWatch().analyze_run(payload)
    assert report.retrieval_metrics["precision@2"] == 0.5
    assert report.answer is not None
