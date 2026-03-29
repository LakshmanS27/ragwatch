"""Generation and grounding analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity


@dataclass(slots=True)
class GroundingAnalysis:
    """Grounding analysis result for a generated answer."""

    score: float
    risk_level: str


def build_prompt(
    query: str,
    context_chunks: Sequence[str],
    *,
    system_prompt: str | None = None,
) -> str:
    """Construct a simple prompt for downstream LLM invocation."""

    resolved_system_prompt = system_prompt or "You are a helpful assistant."
    context = "\n\n".join(context_chunks) if context_chunks else "No context retrieved."
    return (
        "## SYSTEM PROMPT\n"
        f"{resolved_system_prompt}\n\n"
        "## CONTEXT\n"
        f"{context}\n\n"
        "## QUESTION\n"
        f"{query}"
    )


def compute_grounding_score(answer: str, context_chunks: Sequence[str]) -> float:
    """Estimate grounding as lexical-semantic similarity against retrieved context."""

    if not answer.strip() or not context_chunks:
        return 0.0

    documents = [answer, *context_chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    answer_vector = matrix[0]
    context_vectors = matrix[1:]
    similarities = sklearn_cosine_similarity(answer_vector, context_vectors)[0]
    max_score = float(np.max(similarities)) if similarities.size else 0.0
    mean_score = float(np.mean(similarities)) if similarities.size else 0.0
    return round((0.7 * max_score) + (0.3 * mean_score), 4)


def grounding_risk_level(score: float) -> str:
    """Map a grounding score to a qualitative hallucination risk level."""

    if score >= 0.7:
        return "LOW"
    if score >= 0.4:
        return "MEDIUM"
    return "HIGH"


def analyze_grounding(answer: str, context_chunks: Sequence[str]) -> GroundingAnalysis:
    """Analyze the grounding of an answer against retrieved context."""

    score = compute_grounding_score(answer, context_chunks)
    return GroundingAnalysis(score=score, risk_level=grounding_risk_level(score))
