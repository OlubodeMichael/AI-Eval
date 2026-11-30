import pytest
from pydantic import ValidationError

from ai_eval.datasets.models import EvaluationCase


def test_valid_evaluation_case() -> None:
    """A complete evaluation case should be accepted."""

    case = EvaluationCase(
        input="Where is order #1042?",
        actual_output="Your order has shipped.",
        expected_output="Your order has shipped.",
        context=[
            "Order #1042 shipped.",
            "Delivery ETA is unavailable.",
        ],
        expected_behavior=[
            "Use correct order information.",
            "Do not invent delivery dates.",
        ],
    )

    assert case.input == "Where is order #1042?"
    assert case.expected_output == "Your order has shipped."
    assert len(case.context) == 2
    assert len(case.expected_behavior) == 2


def test_minimal_evaluation_case() -> None:
    """Only input and actual_output should be required."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
    )

    assert case.expected_output is None
    assert case.context == []
    assert case.expected_behavior == []


def test_missing_actual_output() -> None:
    """Missing required output should fail validation."""

    with pytest.raises(ValidationError):
        EvaluationCase.model_validate({
            "input": "What is Python?",
        })


def test_empty_input() -> None:
    """Empty input should fail validation."""

    with pytest.raises(ValidationError):
        EvaluationCase(
            input="",
            actual_output="Python is a programming language.",
        )


def test_whitespace_only_input() -> None:
    """Whitespace-only input should fail validation."""

    with pytest.raises(ValidationError):
        EvaluationCase(
            input="   ",
            actual_output="Python is a programming language.",
        )


def test_unexpected_field() -> None:
    """Unknown fields should not be accepted."""

    with pytest.raises(ValidationError):
        EvaluationCase.model_validate({
            "input": "What is Python?",
            "actual_output": "A programming language.",
            "unknown_field": "invalid",
        })
