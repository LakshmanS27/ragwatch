"""Tracing utilities for RAG pipeline analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ragwatch.retrieval import RetrievedChunk


@dataclass(slots=True)
class QueryTrace:
    """Captures the flow of a query through a RAG pipeline."""

    query_text: str
    embedding_shape: tuple[int, ...] | None
    retrieved_chunks: list[RetrievedChunk]
    similarity_scores: list[float]
    prompt: str | None = None


def render_prompt(
    query: str,
    context_chunks: Sequence[str],
    *,
    system_prompt: str | None = None,
    console: Console | None = None,
) -> None:
    """Pretty-print the assembled prompt using rich."""

    active_console = console or Console()
    sections = [
        "## SYSTEM PROMPT",
        system_prompt or "You are a helpful assistant.",
        "",
        "## CONTEXT",
        "\n\n".join(context_chunks) if context_chunks else "No retrieved context.",
        "",
        "## QUESTION",
        query,
    ]
    active_console.print(Panel("\n".join(sections), title="Prompt Visualization", border_style="cyan"))


def render_trace(trace: QueryTrace, console: Console | None = None) -> None:
    """Pretty-print a query trace."""

    active_console = console or Console()
    table = Table(title="Query Trace", show_lines=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Query", trace.query_text)
    table.add_row("Embedding Shape", str(trace.embedding_shape))
    table.add_row("Retrieved Chunks", str(len(trace.retrieved_chunks)))
    table.add_row(
        "Similarity Scores",
        ", ".join(f"{score:.3f}" for score in trace.similarity_scores) or "None",
    )
    active_console.print(table)

    if trace.retrieved_chunks:
        chunk_table = Table(title="Trace Chunk Details", show_lines=False)
        chunk_table.add_column("#", justify="right", style="bold cyan")
        chunk_table.add_column("Chunk ID", style="magenta")
        chunk_table.add_column("Score", justify="right")
        chunk_table.add_column("Text", overflow="fold")
        for index, chunk in enumerate(trace.retrieved_chunks, start=1):
            preview = chunk.text[:160] + ("..." if len(chunk.text) > 160 else "")
            chunk_table.add_row(
                str(index),
                chunk.chunk_id,
                f"{chunk.score:.3f}" if chunk.score is not None else "n/a",
                preview,
            )
        active_console.print(chunk_table)
