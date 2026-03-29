"""Main RAGWatch analysis workflow."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from tqdm.auto import tqdm

from ragwatch.generation import analyze_grounding, build_prompt
from ragwatch.metrics import cosine_similarity
from ragwatch.report import RAGReport
from ragwatch.retrieval import (
    RetrievedChunk,
    compute_retrieval_metrics,
    normalize_retrieved_item,
    summarize_retrieval_issues,
)
from ragwatch.tracer import QueryTrace


class RAGWatch:
    """Analyze and debug Retrieval Augmented Generation pipelines."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.35,
        irrelevant_threshold: float = 0.2,
        show_progress: bool = False,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.irrelevant_threshold = irrelevant_threshold
        self.show_progress = show_progress

    def analyze(
        self,
        *,
        query: str,
        retriever: Any | None = None,
        vector_store: Any | None = None,
        llm: Any | None = None,
        embedder: Any | None = None,
        system_prompt: str | None = None,
        top_k: int = 5,
        relevant_chunk_ids: Iterable[str] | None = None,
        retrieved_chunks: Sequence[Any] | None = None,
        similarity_scores: Sequence[float] | None = None,
        query_embedding: Sequence[float] | np.ndarray | None = None,
        chunk_embeddings: Sequence[Sequence[float] | np.ndarray] | None = None,
        answer: str | None = None,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RAGReport:
        """Run end-to-end analysis for a RAG pipeline invocation."""

        normalized_query_embedding = self._resolve_query_embedding(query, query_embedding, embedder)
        chunks = self._resolve_chunks(query, retrieved_chunks, retriever, vector_store, top_k)
        normalized_chunk_embeddings = self._resolve_chunk_embeddings(chunks, chunk_embeddings, embedder)
        normalized_similarity_scores = self._resolve_similarity_scores(
            similarity_scores,
            chunks,
            normalized_query_embedding,
            normalized_chunk_embeddings,
        )

        for chunk, score in zip(chunks, normalized_similarity_scores):
            if chunk.score is None:
                chunk.score = score

        prompt_text = prompt or build_prompt(query, [chunk.text for chunk in chunks], system_prompt=system_prompt)
        generated_answer = answer or self._resolve_answer(llm, prompt_text)

        retrieval_metrics = (
            compute_retrieval_metrics(chunks, relevant_chunk_ids, k=top_k)
            if relevant_chunk_ids
            else {}
        )
        issues = summarize_retrieval_issues(
            chunks,
            low_similarity_threshold=self.similarity_threshold,
            irrelevant_threshold=self.irrelevant_threshold,
        )

        grounding = analyze_grounding(generated_answer or "", [chunk.text for chunk in chunks])
        if grounding.risk_level == "HIGH":
            issues.append("High hallucination risk detected.")

        trace = QueryTrace(
            query_text=query,
            embedding_shape=tuple(normalized_query_embedding.shape) if normalized_query_embedding is not None else None,
            retrieved_chunks=chunks,
            similarity_scores=normalized_similarity_scores,
            prompt=prompt_text,
        )

        return RAGReport(
            query=query,
            retrieved_chunks=chunks,
            similarity_scores=normalized_similarity_scores,
            retrieval_metrics=retrieval_metrics,
            grounding_score=grounding.score,
            grounding_risk=grounding.risk_level,
            detected_issues=list(dict.fromkeys(issues)),
            answer=generated_answer,
            prompt=prompt_text,
            trace=trace,
            metadata=metadata or {},
        )

    def analyze_run(self, payload: dict[str, Any]) -> RAGReport:
        """Analyze a serialized run payload, primarily for CLI use."""

        retrieved_chunks = payload.get("retrieved_chunks")
        inferred_top_k = len(retrieved_chunks) if retrieved_chunks else 5
        return self.analyze(
            query=payload["query"],
            system_prompt=payload.get("system_prompt"),
            relevant_chunk_ids=payload.get("relevant_chunk_ids"),
            retrieved_chunks=retrieved_chunks,
            similarity_scores=payload.get("similarity_scores"),
            query_embedding=payload.get("query_embedding"),
            chunk_embeddings=payload.get("chunk_embeddings"),
            answer=payload.get("answer"),
            prompt=payload.get("prompt"),
            top_k=int(payload.get("top_k", inferred_top_k)),
            metadata=payload.get("metadata"),
        )

    def _resolve_query_embedding(
        self,
        query: str,
        query_embedding: Sequence[float] | np.ndarray | None,
        embedder: Any | None,
    ) -> np.ndarray | None:
        if query_embedding is not None:
            return np.asarray(query_embedding, dtype=float)
        if embedder is None:
            return None
        return np.asarray(self._embed(embedder, query), dtype=float)

    def _resolve_chunks(
        self,
        query: str,
        provided_chunks: Sequence[Any] | None,
        retriever: Any | None,
        vector_store: Any | None,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if provided_chunks is not None:
            return [normalize_retrieved_item(item, index) for index, item in enumerate(provided_chunks)]

        raw_items = self._invoke_retrieval_backend(query, retriever=retriever, vector_store=vector_store, top_k=top_k)
        return [normalize_retrieved_item(item, index) for index, item in enumerate(raw_items)]

    def _resolve_chunk_embeddings(
        self,
        chunks: Sequence[RetrievedChunk],
        chunk_embeddings: Sequence[Sequence[float] | np.ndarray] | None,
        embedder: Any | None,
    ) -> list[np.ndarray]:
        if chunk_embeddings is not None:
            return [np.asarray(embedding, dtype=float) for embedding in chunk_embeddings]
        if embedder is None or not chunks:
            return []
        iterator = tqdm(chunks, disable=not self.show_progress, desc="Embedding chunks")
        return [np.asarray(self._embed(embedder, chunk.text), dtype=float) for chunk in iterator]

    def _resolve_similarity_scores(
        self,
        provided_scores: Sequence[float] | None,
        chunks: Sequence[RetrievedChunk],
        query_embedding: np.ndarray | None,
        chunk_embeddings: Sequence[np.ndarray],
    ) -> list[float]:
        if provided_scores is not None:
            return [float(score) for score in provided_scores]

        if query_embedding is not None and chunk_embeddings:
            return [cosine_similarity(query_embedding, chunk_embedding) for chunk_embedding in chunk_embeddings]

        return [float(chunk.score) if chunk.score is not None else 0.0 for chunk in chunks]

    def _invoke_retrieval_backend(
        self,
        query: str,
        *,
        retriever: Any | None,
        vector_store: Any | None,
        top_k: int,
    ) -> Sequence[Any]:
        if retriever is not None:
            for method_name in ("retrieve", "get_relevant_documents", "invoke", "search"):
                method = getattr(retriever, method_name, None)
                if callable(method):
                    try:
                        return method(query, top_k=top_k)
                    except TypeError:
                        return method(query)

        if vector_store is not None:
            for method_name in ("similarity_search_with_score", "search", "query", "similarity_search"):
                method = getattr(vector_store, method_name, None)
                if callable(method):
                    try:
                        return method(query, k=top_k)
                    except TypeError:
                        try:
                            return method(query, top_k=top_k)
                        except TypeError:
                            return method(query)

        return []

    def _resolve_answer(self, llm: Any | None, prompt: str) -> str | None:
        if llm is None:
            return None
        for method_name in ("invoke", "generate", "complete", "__call__"):
            method = getattr(llm, method_name, None)
            if callable(method):
                response = method(prompt)
                return self._normalize_llm_response(response)
        return None

    def _embed(self, embedder: Any, text: str) -> Sequence[float]:
        for method_name in ("embed", "embed_query", "encode"):
            method = getattr(embedder, method_name, None)
            if callable(method):
                return method(text)
        if callable(embedder):
            return embedder(text)
        raise TypeError("Embedder must provide embed(), embed_query(), encode(), or be callable.")

    @staticmethod
    def _normalize_llm_response(response: Any) -> str:
        if isinstance(response, str):
            return response
        content = getattr(response, "content", None)
        if content is not None:
            return str(content)
        text = getattr(response, "text", None)
        if text is not None:
            return str(text)
        return str(response)
