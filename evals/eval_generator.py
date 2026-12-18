"""Evaluate generated answers for faithfulness and relevance."""

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

# Support both `python evals/eval_generator.py` and running from inside evals/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generator import Generator

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_PATH = PROJECT_ROOT / "goldens" / "faithfulness_database.json"
DATASET_PATH = PROJECT_ROOT / "goldens" / "faithfulness_dataset.json"
if not DATABASE_PATH.exists() and DATASET_PATH.exists():
    DATABASE_PATH = DATASET_PATH

JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7
GENERATOR_REQUEST_INTERVAL_SECONDS = 13.0


def load_dataset(path=DATABASE_PATH):
    with Path(path).open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    required_fields = {"query", "ideal_context"}
    for index, item in enumerate(dataset):
        missing_fields = required_fields - item.keys()
        if missing_fields:
            raise ValueError(
                f"Dataset row {index} is missing required fields: "
                f"{', '.join(sorted(missing_fields))}"
            )
    return dataset


def run():
    dataset = load_dataset()
    generator = Generator()
    test_cases = []

    for index, item in enumerate(dataset):
        # Keep generator requests sequential and below the observed Gemini RPM limit.
        if index > 0:
            time.sleep(GENERATOR_REQUEST_INTERVAL_SECONDS)

        query = item["query"]
        context = item["ideal_context"]
        answer = generator.generate(query, context)

        test_cases.append(
            LLMTestCase(
                input=query,
                actual_output=answer,
                retrieval_context=context,
            )
        )

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
    ]

    return evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        hyperparameters={
            "generator_model": generator.model,
            "judge_model": JUDGE_MODEL,
            "threshold": THRESHOLD,
            "dataset": str(DATABASE_PATH),
        },
    )


if __name__ == "__main__":
    run()
