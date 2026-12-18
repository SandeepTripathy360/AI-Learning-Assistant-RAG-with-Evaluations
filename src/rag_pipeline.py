"""Run the complete retrieve, rerank, and generate flow."""



import sys
from pathlib import Path
from typing import Any

from langsmith import traceable

# When run as `python src/rag_pipeline.py`, Python puts src/ (not the project
# root) on sys.path. Add the root so the absolute src.* imports resolve.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generator import Generator
from src.reranker import RerankingRetriever


class RagPipeline:
    """Retrieve relevant transcript chunks, rerank them, and answer with Gemini."""

    def __init__(
        self,
        fetch_k: int = 10,
        top_k: int = 5,
        retriever: Any | None = None,
        generator: Generator | None = None,
    ) -> None:
        # Load the vector store and reranker once, then reuse them for each query.
        self.retriever = retriever or RerankingRetriever(
            fetch_k=fetch_k,
            top_k=top_k,
        )
        self.generator = generator or Generator()

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(self, query: str) -> dict[str, Any]:
        """Run retrieval and generation; return the query, context, and answer."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        documents = self.retriever.invoke(query)
        context = [document.page_content for document in documents]
        answer = self.generator.generate(query, context)

        return {
            "query": query,
            "context": context,
            "answer": answer,
        }


if __name__ == "__main__":
    pipeline = RagPipeline()
    result = pipeline.invoke("Why do we need golden datasets?")
    print("QUERY:", result["query"])
    print("ANSWER:", result["answer"])
