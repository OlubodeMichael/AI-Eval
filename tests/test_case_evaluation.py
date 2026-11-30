import pytest
from pydantic import ValidationError

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.runner.models import CaseEvaluation


def test_case_with_multiple_results() -> None:
    """One test case can hold results from multiple metrics."""

    case = EvaluationCase(
        input="Where is order #1042?",
        actual_output="Your order arrives tomorrow.",
        context=[
            "Order shipped. Delivery ETA unavailable.",
        ],
    )

    relevancy = EvaluationResult(
        metric="answer_relevancy",
        score=0.90,
        threshold=0.70,
        status=EvaluationStatus.PASSED,
        reason="The response addresses the question.",
    )

    faithfulness = EvaluationResult(
        metric="faithfulness",
        score=0.30,
        threshold=0.70,
        status=EvaluationStatus.FAILED,
        reason="The delivery date is unsupported.",
    )

    record = CaseEvaluation(
        case=case,
        results=[relevancy, faithfulness],
    )

    assert len(record.results) == 2
    assert record.results[0].status == EvaluationStatus.PASSED
    assert record.results[1].status == EvaluationStatus.FAILED


def test_case_without_results() -> None:
    """A case can be stored before any metrics have run."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
    )

    record = CaseEvaluation(case=case)

    assert record.results == []


def test_nested_data_validation() -> None:
    """A nested payload should parse into case and result models."""

    data = {
        "case": {
            "input": "Where is order #1042?",
            "actual_output": "Your order arrives tomorrow.",
            "context": [
                "Order shipped. Delivery ETA unavailable.",
            ],
        },
        "results": [
            {
                "metric": "answer_relevancy",
                "score": 0.90,
                "threshold": 0.70,
                "status": "passed",
                "reason": "The response addresses the question.",
            },
            {
                "metric": "faithfulness",
                "score": 0.30,
                "threshold": 0.70,
                "status": "failed",
                "reason": "The delivery date is unsupported.",
            },
        ],
    }

    record = CaseEvaluation.model_validate(data)

    assert record.case.input == "Where is order #1042?"
    assert len(record.results) == 2
    assert record.results[0].status == EvaluationStatus.PASSED
    assert record.results[1].status == EvaluationStatus.FAILED


def test_invalid_nested_result() -> None:
    """Invalid metric results should fail with the grouped record."""

    data = {
        "case": {
            "input": "What is Python?",
            "actual_output": "Python is a programming language.",
        },
        "results": [
            {
                "metric": "answer_relevancy",
                "status": "passed",
                "reason": "Missing score.",
            },
        ],
    }

    with pytest.raises(ValidationError):
        CaseEvaluation.model_validate(data)
