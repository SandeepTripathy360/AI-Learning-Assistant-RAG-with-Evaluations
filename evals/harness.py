"""Shared helpers for loading golden sets and reporting DeepEval results."""

import json
from pathlib import Path
from typing import Any


def load_goldens(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate a JSON list of golden records."""
    with Path(path).open(encoding="utf-8") as golden_file:
        goldens = json.load(golden_file)

    if not isinstance(goldens, list):
        raise ValueError(f"Golden file must contain a JSON list: {path}")
    return goldens


def summarize_by_metric(result: Any) -> dict[str, float]:
    """Calculate the average score for each metric in a DeepEval result."""
    scores: dict[str, list[float]] = {}

    for test_result in getattr(result, "test_results", []):
        for metric in getattr(test_result, "metrics_data", []):
            score = getattr(metric, "score", None)
            name = getattr(metric, "name", "metric")
            if score is not None:
                scores.setdefault(name, []).append(float(score))

    return {
        name: sum(metric_scores) / len(metric_scores)
        for name, metric_scores in scores.items()
        if metric_scores
    }


def print_summary(name: str, summary: dict[str, float]) -> None:
    """Print the average scores returned by ``summarize_by_metric``."""
    print(f"{name} evaluation summary")
    if not summary:
        print("No metric scores were returned.")
        return

    for metric_name, score in summary.items():
        print(f"{metric_name}: {score:.3f}")
