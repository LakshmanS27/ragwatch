"""Structured analysis report output."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ragwatch.retrieval import RetrievedChunk, chunks_to_dataframe
from ragwatch.tracer import QueryTrace, render_trace


@dataclass(slots=True)
class RAGReport:
    """Stores the result of a RAGWatch analysis run."""

    query: str
    retrieved_chunks: list[RetrievedChunk]
    similarity_scores: list[float]
    retrieval_metrics: dict[str, float]
    grounding_score: float
    detected_issues: list[str]
    answer: str | None = None
    grounding_risk: str | None = None
    prompt: str | None = None
    trace: QueryTrace | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report into a JSON-friendly dictionary."""

        return {
            "query": self.query,
            "retrieved_chunks": [asdict(chunk) for chunk in self.retrieved_chunks],
            "similarity_scores": self.similarity_scores,
            "retrieval_metrics": self.retrieval_metrics,
            "grounding_score": self.grounding_score,
            "grounding_risk": self.grounding_risk,
            "detected_issues": self.detected_issues,
            "answer": self.answer,
            "prompt": self.prompt,
            "trace": asdict(self.trace) if self.trace else None,
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Export the report as a JSON string."""

        return json.dumps(self.to_dict(), indent=indent)

    def show(self, console: Console | None = None) -> None:
        """Render the report to the console using rich."""

        active_console = console or Console()
        active_console.print(Panel.fit("RAGWatch Debug Report", style="bold green"))
        active_console.print(f"[bold]Query:[/bold] {self.query}")

        chunk_table = Table(title="Top Retrieved Chunks")
        chunk_table.add_column("#", justify="right", style="bold cyan")
        chunk_table.add_column("Chunk ID", style="magenta")
        chunk_table.add_column("Score", justify="right")
        chunk_table.add_column("Preview", overflow="fold")
        for index, chunk in enumerate(self.retrieved_chunks, start=1):
            preview = chunk.text[:120] + ("..." if len(chunk.text) > 120 else "")
            chunk_table.add_row(
                str(index),
                chunk.chunk_id,
                f"{chunk.score:.2f}" if chunk.score is not None else "n/a",
                preview,
            )
        active_console.print(chunk_table)

        metrics_table = Table(title="Metrics")
        metrics_table.add_column("Metric", style="bold cyan")
        metrics_table.add_column("Value", justify="right")
        for key, value in self.retrieval_metrics.items():
            metrics_table.add_row(key, f"{value:.2f}")
        metrics_table.add_row("grounding_score", f"{self.grounding_score:.2f}")
        if self.grounding_risk:
            metrics_table.add_row("hallucination_risk", self.grounding_risk)
        active_console.print(metrics_table)

        if self.detected_issues:
            issue_panel = Panel("\n".join(f"- {issue}" for issue in self.detected_issues), title="Issues Detected")
            active_console.print(issue_panel)

        if self.prompt:
            active_console.print(Panel(self.prompt, title="Prompt Visualization", border_style="cyan"))

        if self.answer:
            active_console.print(Panel(self.answer, title="Generated Answer", border_style="green"))

        if self.trace:
            render_trace(self.trace, console=active_console)

        frame = chunks_to_dataframe(self.retrieved_chunks)
        if not frame.empty:
            active_console.print(Panel(frame.to_string(index=False), title="Chunk DataFrame View"))
