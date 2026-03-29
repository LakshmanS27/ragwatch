"""Basic end-to-end example for ragwatch."""

from __future__ import annotations

from ragwatch import RAGWatch


class DemoEmbedder:
    def embed(self, text: str) -> list[float]:
        return [float(len(text)), float(text.lower().count("gradient")), float(text.lower().count("loss"))]


class DemoRetriever:
    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        chunks = [
            {
                "id": "gd-1",
                "text": "Gradient descent is an optimization algorithm that iteratively moves in the direction of steepest descent.",
                "score": 0.91,
            },
            {
                "id": "gd-2",
                "text": "A learning rate determines how large each parameter update should be.",
                "score": 0.85,
            },
            {
                "id": "gd-3",
                "text": "Mini-batch training uses small subsets of data per step.",
                "score": 0.71,
            },
        ]
        return chunks[:top_k]


class DemoLLM:
    def invoke(self, prompt: str) -> str:
        return (
            "Gradient descent is an optimization algorithm that updates model parameters "
            "iteratively to minimize a loss function."
        )


if __name__ == "__main__":
    watch = RAGWatch()
    report = watch.analyze(
        query="What is gradient descent?",
        retriever=DemoRetriever(),
        embedder=DemoEmbedder(),
        llm=DemoLLM(),
        relevant_chunk_ids=["gd-1", "gd-2"],
    )
    report.show()
