import json
from pathlib import Path

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.runner.engine import run_dataset, run_evaluations


def evaluate_contains_python(
    case: EvaluationCase,
) -> EvaluationResult:
    """A simple rule evaluator for testing the runner."""

    passed = "python" in case.actual_output.lower()

    return EvaluationResult(
        metric="contains_python",
        score=1.0 if passed else 0.0,
        threshold=1.0,
        status=(
            EvaluationStatus.PASSED
            if passed
            else EvaluationStatus.FAILED
        ),
        reason=(
            "Response contains Python."
            if passed
            else "Response does not contain Python."
        ),
    )


def test_runner_with_multiple_evaluators() -> None:
    """Each case should receive one result per selected evaluator."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="Python is a programming language.",
            expected_output="Python is a programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="FastAPI is a web framework.",
            expected_output="FastAPI is a Python framework.",
        ),
    ]

    records = run_evaluations(
        cases,
        [evaluate_exact_match, evaluate_contains_python],
    )

    assert len(records) == 2
    assert [result.metric for result in records[0].results] == [
        "exact_match",
        "contains_python",
    ]
    assert records[0].results[0].status == EvaluationStatus.PASSED
    assert records[0].results[1].status == EvaluationStatus.PASSED
    assert records[1].results[0].status == EvaluationStatus.FAILED
    assert records[1].results[1].status == EvaluationStatus.FAILED


def test_runner_with_missing_expected_output() -> None:
    """A missing reference should be stored as a skipped result."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="Python is a programming language.",
        ),
    ]

    records = run_evaluations(cases, [evaluate_exact_match])

    assert records[0].results[0].status == EvaluationStatus.SKIPPED
    assert records[0].results[0].score is None


def test_run_dataset(tmp_path: Path) -> None:
    """A dataset file should be loaded and evaluated in one call."""

    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        json.dumps([
            {
                "input": "What is Python?",
                "actual_output": "Python is a programming language.",
                "expected_output": "Python is a programming language.",
            },
            {
                "input": "What is Java?",
                "actual_output": "Java is a programming language.",
                "expected_output": "Java is a programming language.",
            },
        ]),
        encoding="utf-8",
    )

    records = run_dataset(
        dataset_file,
        [evaluate_exact_match, evaluate_contains_python],
    )

    assert len(records) == 2
    assert records[0].results[0].status == EvaluationStatus.PASSED
    assert records[0].results[1].status == EvaluationStatus.PASSED
    assert records[1].results[0].status == EvaluationStatus.PASSED
    assert records[1].results[1].status == EvaluationStatus.FAILED
