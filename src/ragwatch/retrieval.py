"""Retrieval analysis helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import pandas as pd

from ragwatch.metrics import (
    mean_average_precision,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)


@dataclass(slots=True)
class RetrievedChunk:
    """Normalized representation of a retrieved chunk."""

    chunk_id: str
    text: str
    score: float | None = None
    metadata: dict[str, Any] | None = None


def normalize_retrieved_item(item: Any, index: int) -> RetrievedChunk:
    """Normalize a retriever result into a RetrievedChunk."""

    if isinstance(item, RetrievedChunk):
        return item

    score: float | None = None
    metadata: dict[str, Any] | None = None
    text: str
    chunk_id: str

    if isinstance(item, tuple) and len(item) == 2:
        payload, raw_score = item
        score = float(raw_score) if raw_score is not None else None
        item = payload

    if isinstance(item, str):
        text = item
        chunk_id = f"chunk-{index}"
    elif isinstance(item, dict):
        text = str(item.get("text") or item.get("page_content") or item.get("content") or "")
        chunk_id = str(item.get("id") or item.get("chunk_id") or f"chunk-{index}")
        metadata = item.get("metadata")
        if "score" in item and item["score"] is not None:
            score = float(item["score"])
    else:
        text = str(
            getattr(item, "page_content", None)
            or getattr(item, "text", None)
            or getattr(item, "content", None)
            or ""
        )
        chunk_id = str(getattr(item, "id", None) or getattr(item, "chunk_id", None) or f"chunk-{index}")
        metadata = getattr(item, "metadata", None)
        item_score = getattr(item, "score", None)
        if item_score is not None:
            score = float(item_score)

    return RetrievedChunk(chunk_id=chunk_id, text=text, score=score, metadata=metadata)


def chunks_to_dataframe(chunks: Sequence[RetrievedChunk]) -> pd.DataFrame:
    """Convert retrieved chunks to a DataFrame for inspection/export."""

    return pd.DataFrame(
        [
            {
                "rank": index + 1,
                "chunk_id": chunk.chunk_id,
                "score": chunk.score,
                "text": chunk.text,
            }
            for index, chunk in enumerate(chunks)
        ]
    )


def compute_retrieval_metrics(
    chunks: Sequence[RetrievedChunk],
    relevant_chunk_ids: Iterable[str],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute standard ranked retrieval metrics."""

    retrieved_ids = [chunk.chunk_id for chunk in chunks]
    relevant_ids = list(relevant_chunk_ids)
    return {
        f"precision@{k}": precision_at_k(retrieved_ids, relevant_ids, k),
        f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr": mean_reciprocal_rank(retrieved_ids, relevant_ids),
        "map": mean_average_precision(retrieved_ids, relevant_ids),
    }


def detect_duplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Return duplicate chunk texts found in retrieval results."""

    normalized_texts = [chunk.text.strip().lower() for chunk in chunks if chunk.text.strip()]
    counts = Counter(normalized_texts)
    return [text for text, count in counts.items() if count > 1]


def detect_low_similarity_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    threshold: float = 0.35,
) -> list[RetrievedChunk]:
    """Return chunks with scores below a similarity threshold."""

    return [chunk for chunk in chunks if chunk.score is not None and chunk.score < threshold]


def detect_irrelevant_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    threshold: float = 0.2,
) -> list[RetrievedChunk]:
    """Return chunks that appear irrelevant based on very low scores."""

    return [chunk for chunk in chunks if chunk.score is not None and chunk.score < threshold]


def summarize_retrieval_issues(
    chunks: Sequence[RetrievedChunk],
    *,
    low_similarity_threshold: float = 0.35,
    irrelevant_threshold: float = 0.2,
) -> list[str]:
    """Summarize common retrieval quality issues."""

    issues: list[str] = []

    if detect_duplicate_chunks(chunks):
        issues.append("Duplicate chunks detected in retrieval results.")

    if detect_low_similarity_chunks(chunks, threshold=low_similarity_threshold):
        issues.append("Low retrieval similarity detected.")

    if detect_irrelevant_chunks(chunks, threshold=irrelevant_threshold):
        issues.append("Potentially irrelevant chunks detected.")

    if len(chunks) >= 2:
        unique_ratio = len({chunk.text.strip().lower() for chunk in chunks}) / len(chunks)
        if unique_ratio < 0.75:
            issues.append("Chunk overlap too large.")

    return issues
