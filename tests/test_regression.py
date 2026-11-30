from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.regression.comparison import compare_runs
from ai_eval.runner.models import CaseEvaluation


def record(
    output: str,
    score: float | None,
    status: EvaluationStatus,
    *,
    metric: str = "faithfulness:llm",
    threshold: float | None = 0.7,
    case_input: str = "When will my order arrive?",
) -> CaseEvaluation:
    """Create a test evaluation record."""

    result = EvaluationResult(
        metric=metric,
        score=score if status in {
            EvaluationStatus.PASSED,
            EvaluationStatus.FAILED,
        } else None,
        threshold=threshold,
        status=status,
        reason="Test evaluation result.",
    )
    return CaseEvaluation(
        case=EvaluationCase(
            input=case_input,
            actual_output=output,
            context=[
                "Order shipped. No delivery date available.",
            ],
        ),
        results=[result],
    )


def test_pass_to_fail() -> None:
    """Crossing from pass to fail is a regression even below the score tolerance."""

    changes = compare_runs(
        [record("Supported answer.", 0.71, EvaluationStatus.PASSED)],
        [record("Unsupported answer.", 0.69, EvaluationStatus.FAILED)],
    )

    change = changes[0]
    assert change.classification == "regression"
    assert change.score_delta == -0.02
    assert change.case_index == 1
    assert change.reason == "A previously passing check now fails."


def test_significant_score_decline() -> None:
    """A score drop of 0.10 or more is a regression while the status stays passed."""

    changes = compare_runs(
        [record("Strong answer.", 0.95, EvaluationStatus.PASSED)],
        [record("Weaker answer.", 0.80, EvaluationStatus.PASSED)],
    )

    change = changes[0]
    assert change.classification == "regression"
    assert change.score_delta == -0.15
    assert change.reason == "The score declined by 0.15."


def test_small_score_change() -> None:
    """A score change below 0.10 is unchanged when the status stays the same."""

    changes = compare_runs(
        [record("Strong answer.", 0.90, EvaluationStatus.PASSED)],
        [record("Similar answer.", 0.85, EvaluationStatus.PASSED)],
    )

    change = changes[0]
    assert change.classification == "unchanged"
    assert change.score_delta == -0.05
    assert change.reason == "No meaningful change was detected."


def test_fail_to_pass() -> None:
    """A failing check that now passes is an improvement."""

    changes = compare_runs(
        [record("Unsupported answer.", 0.40, EvaluationStatus.FAILED)],
        [record("Supported answer.", 0.90, EvaluationStatus.PASSED)],
    )

    change = changes[0]
    assert change.classification == "improvement"
    assert change.score_delta == 0.5
    assert change.reason == "A previously failing check now passes."


def test_skipped_evaluation() -> None:
    """A skipped check does not prove that the application changed."""

    changes = compare_runs(
        [record("Supported answer.", 0.90, EvaluationStatus.PASSED)],
        [record("Another answer.", None, EvaluationStatus.SKIPPED)],
    )

    change = changes[0]
    assert change.classification == "inconclusive"
    assert change.candidate_status == EvaluationStatus.SKIPPED
    assert change.score_delta is None
    assert change.reason == "A skipped check cannot be compared."


def test_mismatched_dataset() -> None:
    """Different questions cannot be compared as the same test case."""

    changes = compare_runs(
        [record(
            "Supported answer.",
            0.90,
            EvaluationStatus.PASSED,
            case_input="When will my order arrive?",
        )],
        [record(
            "Different answer.",
            0.40,
            EvaluationStatus.FAILED,
            case_input="What is the refund policy?",
        )],
    )

    change = changes[0]
    assert change.classification == "inconclusive"
    assert change.score_delta is None
    assert change.reason == "The evaluation cases do not match."


def test_missing_metric() -> None:
    """A metric present in only one run is inconclusive."""

    changes = compare_runs(
        [record(
            "Supported answer.",
            0.90,
            EvaluationStatus.PASSED,
            metric="faithfulness:llm",
        )],
        [record(
            "Supported answer.",
            0.90,
            EvaluationStatus.PASSED,
            metric="answer_relevancy:llm",
        )],
    )

    assert len(changes) == 2
    assert {change.metric for change in changes} == {
        "answer_relevancy:llm",
        "faithfulness:llm",
    }
    assert all(
        change.classification == "inconclusive"
        for change in changes
    )


def test_different_thresholds() -> None:
    """The same score is not comparable when the passing threshold changed."""

    changes = compare_runs(
        [record(
            "Supported answer.",
            0.90,
            EvaluationStatus.PASSED,
            threshold=0.7,
        )],
        [record(
            "Supported answer.",
            0.90,
            EvaluationStatus.PASSED,
            threshold=0.8,
        )],
    )

    change = changes[0]
    assert change.classification == "inconclusive"
    assert change.score_delta is None
    assert change.reason == "The evaluation thresholds do not match."
