# eval_retriever.py
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.models import GeminiModel
from deepeval.evaluate import AsyncConfig

# Allow `python evals/eval_retriever.py` to import modules from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import build_retriever

load_dotenv()

GOLDEN_PATH = PROJECT_ROOT / "goldens" / "retriever_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def load_goldens(path):
    """Load the question and expected answer records used by this evaluation."""
    with Path(path).open(encoding="utf-8") as golden_file:
        return json.load(golden_file)


def summarize_by_metric(result):
    """Return DeepEval's result so callers can inspect its per-test metrics."""
    return result


def print_summary(name, result):
    print(f"{name} evaluation complete")
    for test_result in getattr(result, "test_results", []):
        print(f"{test_result.name}: {test_result.success}")
        for metric in test_result.metrics_data:
            print(f"  {metric.name}: {metric.score:.3f}")


def run(retriever):

    goldens = load_goldens(GOLDEN_PATH)
 
    test_cases = []
    for g in goldens:

        retrieved = retriever.invoke(g["query"])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

   
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "chroma_bge_base",
            "embedding_model": "BAAI/bge-base-en-v1.5",
            "chunk_size": 1200,
            "chunk_overlap": 179,
            "top_k": 5,
            "judge_model": JUDGE_MODEL,
            "golden_set": str(GOLDEN_PATH),
        },
    )
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(build_retriever())


if __name__ == "__main__":
    print_summary("retriever", run_local())
