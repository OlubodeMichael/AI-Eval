
import pytest
from pydantic import ValidationError

from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)


def test_passed_evaluation():
    result = EvaluationResult(
        metric="answer_relevancy",
        score=0.90,
        threshold=0.70,
        status=EvaluationStatus.PASSED,
        reason="The response addresses the user's question.",
    )

    assert result.status == EvaluationStatus.PASSED
    assert result.score == 0.90


def test_failed_evaluation():
    result = EvaluationResult(
        metric="faithfulness",
        score=0.30,
        threshold=0.70,
        status=EvaluationStatus.FAILED,
        reason="The response contains unsupported information.",
    )

    assert result.status == EvaluationStatus.FAILED


def test_skipped_evaluation():
    result = EvaluationResult(
        metric="faithfulness",
        status=EvaluationStatus.SKIPPED,
        reason="No reference context was provided.",
    )

    assert result.score is None


def test_error_evaluation():
    result = EvaluationResult(
        metric="answer_relevancy",
        status=EvaluationStatus.ERROR,
        reason="The evaluation model was unavailable.",
    )

    assert result.score is None


def test_score_outside_range():
    with pytest.raises(ValidationError):
        EvaluationResult(
            metric="answer_relevancy",
            score=1.5,
            status=EvaluationStatus.PASSED,
            reason="Invalid score.",
        )


def test_invalid_status():
    with pytest.raises(ValidationError):
        EvaluationResult(
            metric="answer_relevancy",
            score=0.8,
            status="successful",
            reason="Invalid status.",
        )


def test_passed_result_requires_score():
    with pytest.raises(ValidationError):
        EvaluationResult(
            metric="answer_relevancy",
            status=EvaluationStatus.PASSED,
            reason="Missing score.",
        )


def test_skipped_result_cannot_have_score():
    with pytest.raises(ValidationError):
        EvaluationResult(
            metric="faithfulness",
            score=0.5,
            status=EvaluationStatus.SKIPPED,
            reason="Missing reference context.",
        )
