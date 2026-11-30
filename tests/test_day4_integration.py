from pathlib import Path

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
    evaluate_faithfulness,
)
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.reporting.summary import summarize_evaluations
from ai_eval.runner.engine import run_dataset, run_evaluations
from ai_eval.runner.models import CaseEvaluation

DAY4_DATASET = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "datasets"
    / "day4_sample.json"
)


@pytest.fixture
def fake_deepeval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace paid AI judges with predictable test doubles."""

    class FakeRelevancyMetric:
        def __init__(self, **kwargs: object) -> None:
            self.score: float | None = None
            self.reason: str | None = None

        def measure(self, test_case: object) -> None:
            self.score = 0.9
            self.reason = "Mocked relevant response."

    class FakeFaithfulnessMetric:
        def __init__(self, **kwargs: object) -> None:
            self.score: float | None = None
            self.reason: str | None = None

        def measure(self, test_case: object) -> None:
            output = getattr(test_case, "actual_output", "")
            if "tomorrow" in output:
                self.score = 0.3
                self.reason = "The delivery date is unsupported."
                return

            self.score = 1.0
            self.reason = "The response is supported by the context."

    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.AnswerRelevancyMetric",
        FakeRelevancyMetric,
    )
    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.FaithfulnessMetric",
        FakeFaithfulnessMetric,
    )


def test_end_to_end_evaluation(fake_deepeval: None) -> None:
    """A dataset should produce one result per case and metric."""

    records = run_dataset(
        DAY4_DATASET,
        [
            evaluate_exact_match,
            evaluate_answer_relevancy,
            evaluate_faithfulness,
        ],
    )

    assert len(records) == 3
    assert all(len(record.results) == 3 for record in records)
    assert [result.status for result in records[0].results] == [
        EvaluationStatus.FAILED,
        EvaluationStatus.PASSED,
        EvaluationStatus.FAILED,
    ]
    assert [result.status for result in records[1].results] == [
        EvaluationStatus.PASSED,
        EvaluationStatus.PASSED,
        EvaluationStatus.SKIPPED,
    ]
    assert [result.status for result in records[2].results] == [
        EvaluationStatus.SKIPPED,
        EvaluationStatus.PASSED,
        EvaluationStatus.SKIPPED,
    ]

    summary = summarize_evaluations(records)

    assert summary == {
        "total_cases": 3,
        "total_evaluations": 9,
        "passed": 4,
        "failed": 2,
        "skipped": 3,
        "errors": 0,
        "pass_rate": 0.6667,
    }


def test_evaluator_failure_does_not_stop_runner() -> None:
    """One crashing evaluator should not cancel the remaining checks."""

    def failing_evaluator(case: EvaluationCase) -> EvaluationResult:
        raise RuntimeError("OPENAI_API_KEY=secret")

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a programming language.",
    )

    records = run_evaluations(
        [case],
        [failing_evaluator, evaluate_exact_match],
    )

    error_result, exact_result = records[0].results

    assert error_result.status == EvaluationStatus.ERROR
    assert error_result.score is None
    assert "secret" not in error_result.reason
    assert exact_result.status == EvaluationStatus.PASSED


def test_summary_without_completed_evaluations() -> None:
    """Skipped and errored checks should not create a pass rate."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
    )
    records = [
        CaseEvaluation(
            case=case,
            results=[
                EvaluationResult(
                    metric="exact_match",
                    status=EvaluationStatus.SKIPPED,
                    reason="Expected output was not provided.",
                ),
                EvaluationResult(
                    metric="faithfulness",
                    status=EvaluationStatus.ERROR,
                    reason="The evaluator failed unexpectedly.",
                ),
            ],
        )
    ]

    summary = summarize_evaluations(records)

    assert summary["passed"] == 0
    assert summary["failed"] == 0
    assert summary["skipped"] == 1
    assert summary["errors"] == 1
    assert summary["pass_rate"] is None
