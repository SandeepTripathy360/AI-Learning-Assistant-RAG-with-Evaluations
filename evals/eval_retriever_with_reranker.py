import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

# Make project packages importable when this file is run directly from evals/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = PROJECT_ROOT / "goldens" / "retriever_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"  
THRESHOLD = 0.7


def main():
    # Load the golden set and run retrieval for each question.
    with GOLDEN_PATH.open(encoding="utf-8") as f:
        goldens = json.load(f)

    retriever = RerankingRetriever()
    test_cases = []

    for golden in goldens:
        query = golden["query"]
        retrieved = retriever.invoke(query)
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=query,
                expected_output=golden["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "reranker",
            "embedding_model": "BAAI/bge-base-en-v1.5",
            "chunk_size": 1200,
            "chunk_overlap": 179,
            "top_k": 5,
            "judge_model": JUDGE_MODEL,
            "golden_set": str(GOLDEN_PATH),
        },
    )


if __name__ == "__main__":
    main()
