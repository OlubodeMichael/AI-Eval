import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_faithfulness,
)
from ai_eval.evaluators.models import EvaluationStatus


@pytest.fixture
def sample_case() -> EvaluationCase:
    """Return a case whose context can support a faithfulness check."""

    return EvaluationCase(
        input="When will order #1042 arrive?",
        actual_output=(
            "Your order has shipped and will arrive tomorrow."
        ),
        context=[
            "Order #1042 shipped.",
            "Estimated delivery date unavailable.",
        ],
    )


@pytest.mark.parametrize(
    ("score", "expected_status"),
    [
        (0.90, EvaluationStatus.PASSED),
        (0.30, EvaluationStatus.FAILED),
        (0.70, EvaluationStatus.PASSED),
    ],
)
def test_faithfulness_scoring(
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
        "ai_eval.evaluators.deepeval_adapter.FaithfulnessMetric",
        FakeMetric,
    )

    result = evaluate_faithfulness(sample_case)

    assert result.metric == "faithfulness"
    assert result.status == expected_status
    assert result.score == score
    assert result.threshold == 0.7


def test_faithfulness_missing_context() -> None:
    """Faithfulness should skip when no evidence was supplied."""

    case = EvaluationCase(
        input="When will order #1042 arrive?",
        actual_output="Your order will arrive tomorrow.",
    )

    result = evaluate_faithfulness(case)

    assert result.status == EvaluationStatus.SKIPPED
    assert result.score is None
    assert result.reason == "No retrieval context was provided."


def test_faithfulness_empty_context_passages() -> None:
    """Blank passages should not count as supporting evidence."""

    case = EvaluationCase(
        input="When will order #1042 arrive?",
        actual_output="Your order will arrive tomorrow.",
        context=["   ", ""],
    )

    result = evaluate_faithfulness(case)

    assert result.status == EvaluationStatus.SKIPPED
    assert result.score is None


def test_faithfulness_judge_failure(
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
        "ai_eval.evaluators.deepeval_adapter.FaithfulnessMetric",
        FailingMetric,
    )

    result = evaluate_faithfulness(sample_case)

    assert result.status == EvaluationStatus.ERROR
    assert result.score is None
    assert "DeepEval evaluation failed: RuntimeError." in result.reason


def test_faithfulness_missing_score(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
) -> None:
    """A judge that returns no score should not produce a pass or fail."""

    class MissingScoreMetric:
        def __init__(self, **kwargs: object) -> None:
            self.score = None
            self.reason = "The judge did not score the response."

        def measure(self, test_case: object) -> None:
            return None

    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.FaithfulnessMetric",
        MissingScoreMetric,
    )

    result = evaluate_faithfulness(sample_case)

    assert result.status == EvaluationStatus.ERROR
    assert result.score is None
    assert result.reason == "DeepEval returned no evaluation score."
