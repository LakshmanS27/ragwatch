"""Similarity and retrieval metric utilities."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
from sklearn.metrics.pairwise import euclidean_distances


def _to_2d_array(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("Expected a 1D or 2D vector-like input.")
    return array


def cosine_similarity(
    left: Sequence[float] | np.ndarray,
    right: Sequence[float] | np.ndarray,
) -> float:
    """Return cosine similarity between two embeddings."""

    left_array = _to_2d_array(left)
    right_array = _to_2d_array(right)
    return float(sklearn_cosine_similarity(left_array, right_array)[0, 0])


def euclidean_distance(
    left: Sequence[float] | np.ndarray,
    right: Sequence[float] | np.ndarray,
) -> float:
    """Return Euclidean distance between two embeddings."""

    left_array = _to_2d_array(left)
    right_array = _to_2d_array(right)
    return float(euclidean_distances(left_array, right_array)[0, 0])


def precision_at_k(
    retrieved_items: Sequence[str],
    relevant_items: Iterable[str],
    k: int,
) -> float:
    """Compute precision at k."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")
    retrieved_top_k = list(retrieved_items[:k])
    if not retrieved_top_k:
        return 0.0
    relevant_set = set(relevant_items)
    hits = sum(1 for item in retrieved_top_k if item in relevant_set)
    return hits / len(retrieved_top_k)


def recall_at_k(
    retrieved_items: Sequence[str],
    relevant_items: Iterable[str],
    k: int,
) -> float:
    """Compute recall at k."""

    relevant_set = set(relevant_items)
    if not relevant_set:
        return 0.0
    retrieved_top_k = list(retrieved_items[:k])
    hits = sum(1 for item in retrieved_top_k if item in relevant_set)
    return hits / len(relevant_set)


def mean_reciprocal_rank(
    retrieved_items: Sequence[str],
    relevant_items: Iterable[str],
) -> float:
    """Compute reciprocal rank for one ranked retrieval result list."""

    relevant_set = set(relevant_items)
    if not relevant_set:
        return 0.0
    for rank, item in enumerate(retrieved_items, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def mean_average_precision(
    retrieved_items: Sequence[str],
    relevant_items: Iterable[str],
) -> float:
    """Compute average precision for one ranked retrieval result list."""

    relevant_set = set(relevant_items)
    if not relevant_set:
        return 0.0

    precision_sum = 0.0
    hits = 0
    for rank, item in enumerate(retrieved_items, start=1):
        if item in relevant_set:
            hits += 1
            precision_sum += hits / rank

    if hits == 0:
        return 0.0
    return precision_sum / len(relevant_set)
