# eval_application.py
import sys
from pathlib import Path

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric

# When run directly, Python places evals/ on sys.path instead of the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import RagPipeline
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv(PROJECT_ROOT / ".env")

GOLDEN_PATH = PROJECT_ROOT / "goldens" / "correctness_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag):
    # 1. LOAD queries + ideal answers
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE INJECTED PIPELINE per query, build a test case from LIVE output
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["question"])          # retrieve -> rerank -> generate

        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                retrieval_context=result["context"],
                expected_output=g["ideal_answer"],
            )
        )

    # 3. THREE APPLICATION-LEVEL QUALITY METRICS

    # 3a. CORRECTNESS --- reference-based, judges TRUTH (not coverage or length)
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
            "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
            "Do NOT deduct for brevity, missing elaboration, or omitted points --- omissions are not errors here.",
            "Additional correct information must NEVER lower the score.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually correct and consistent. No contradictions. Brevity is fine."),
            Rubric(score_range=(5, 8),  expected_outcome="Mostly correct but one minor inaccuracy."),
            Rubric(score_range=(0, 4),  expected_outcome="Contains a clear factual error or a claim that contradicts the expected output."),
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    # 3b. COMPLETENESS --- reference-based, judges COVERAGE (not correctness)
    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the main parts of the question and the central answer in the expected output.",
            "Use the retrieval context to determine which expected details were available to the generator. Only require details that are supported by that context; do not penalize missing details that the context does not provide.",
            "Check whether the actual output answers every part of the question and includes the main relevant supporting details available in the retrieval context. Accept concise paraphrases and equivalent wording.",
            "Judge coverage only. Factual correctness is scored separately, so do not lower completeness because a covered point is inaccurate.",
            "Be lenient with secondary examples or minor details: if the answer covers the central idea and all requested parts, a missing secondary detail should cause only a small deduction.",
            "Give a score below the 0.7 threshold only when the answer misses a central idea or leaves an important part of the question unanswered despite support in the retrieval context.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Answers every requested part and covers nearly all central details supported by the retrieved context."),
            Rubric(score_range=(7, 8), expected_outcome="Answers the main question and its requested parts, with at most a minor or secondary omission."),
            Rubric(score_range=(5, 6), expected_outcome="Covers part of the answer but omits an important supported point or a requested part."),
            Rubric(score_range=(0, 4), expected_outcome="Misses the central answer or most of the requested parts."),
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    
    # 4. EVALUATE 
    result = evaluate(test_cases=test_cases, metrics=[correctness, completeness])
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("application", run_local())
