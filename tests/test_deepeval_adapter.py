import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
)
from ai_eval.evaluators.models import EvaluationStatus


@pytest.fixture
def sample_case() -> EvaluationCase:
    """Return a case that does not need an expected answer."""

    return EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
    )


@pytest.mark.parametrize(
    ("score", "expected_status"),
    [
        (0.90, EvaluationStatus.PASSED),
        (0.30, EvaluationStatus.FAILED),
    ],
)
def test_answer_relevancy_scoring(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
    score: float,
    expected_status: EvaluationStatus,
) -> None:
    """A mocked judge score should become the matching status."""

    class FakeMetric:
        def __init__(self, **kwargs: object) -> None:
            self.score = score
            self.reason = "Mocked judge explanation."

        def measure(self, test_case: object) -> None:
            return None

    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.AnswerRelevancyMetric",
        FakeMetric,
    )

    result = evaluate_answer_relevancy(sample_case)

    assert result.status == expected_status
    assert result.score == score
    assert result.threshold == 0.7
    assert result.metric == "answer_relevancy"
    assert result.reason == "Mocked judge explanation."


def test_deepeval_error_handling(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
) -> None:
    """A failed judge call should become a structured error result."""

    class FailingMetric:
        def __init__(self, **kwargs: object) -> None:
            return None

        def measure(self, test_case: object) -> None:
            raise RuntimeError("judge unavailable")

    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.AnswerRelevancyMetric",
        FailingMetric,
    )

    result = evaluate_answer_relevancy(sample_case)

    assert result.status == EvaluationStatus.ERROR
    assert result.score is None
    assert "DeepEval evaluation failed: RuntimeError." in result.reason
