"""Saved-run and model compatibility after telemetry integration."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import (
    ReportStorageError,
    load_evaluation_run,
    save_evaluation_run,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    CostRecord,
    JudgeTelemetry,
    TokenUsage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAVED_V1_BASELINE = REPO_ROOT / "reports" / "baseline.json"
V1_RUN_PAYLOAD = {
    "schema_version": 1,
    "run_id": "2351d079-c684-4d9e-a1a4-5fd369a2e402",
    "created_at": "2026-11-30T19:10:01.381647Z",
    "app_version": "v1.0.0",
    "dataset_name": "customer-support-tests",
    "records": [
        {
            "case": {
                "input": "What is Python?",
                "actual_output": "Python is a programming language.",
                "expected_output": "Python is a programming language.",
                "context": [],
                "expected_behavior": [],
            },
            "results": [
                {
                    "metric": "exact_match",
                    "score": 1.0,
                    "threshold": 1.0,
                    "status": "passed",
                    "reason": "Actual output matches expected output.",
                }
            ],
        }
    ],
}


def _case() -> EvaluationCase:
    """Return one evaluation case with no telemetry of its own."""

    return EvaluationCase(
        input="Where is order #1042?",
        actual_output="Your order arrives tomorrow.",
    )


def _result(metric: str, score: float) -> EvaluationResult:
    """Return a passing metric result without judge telemetry."""

    return EvaluationResult(
        metric=metric,
        score=score,
        threshold=0.7,
        status=EvaluationStatus.PASSED,
        reason="The response addresses the question.",
    )


def _application_telemetry() -> ApplicationTelemetry:
    """Return illustrative application measurements with unknown cost."""

    return ApplicationTelemetry(
        source="http_api",
        model_name="example-model",
        latency_ms=1240.5,
        usage=TokenUsage(
            input_tokens=150,
            output_tokens=80,
            total_tokens=230,
        ),
        request_id="req-123",
    )


def _judge_telemetry(latency_ms: float) -> JudgeTelemetry:
    """Return illustrative judge measurements for one metric."""

    return JudgeTelemetry(
        model_name="judge-model",
        provider="example-provider",
        latency_ms=latency_ms,
        usage=TokenUsage(input_tokens=600, output_tokens=120),
        cost=CostRecord(
            amount_usd=Decimal("0.0042"),
            source="estimated",
        ),
    )


def test_v1_records_remain_valid_without_telemetry() -> None:
    """An old evaluation still needs only its case, score, and status."""

    record = CaseEvaluation(
        case=_case(),
        results=[_result("answer_relevancy", 0.9)],
    )

    assert record.application_telemetry is None
    assert record.results[0].judge_telemetry is None
    assert record.results[0].score == 0.9
    assert record.results[0].status == EvaluationStatus.PASSED


def test_telemetry_attaches_without_mixing_operations() -> None:
    """Application and judge measurements stay on their own records."""

    relevancy = _result("answer_relevancy", 0.9)
    relevancy.judge_telemetry = _judge_telemetry(2500)
    faithfulness = _result("faithfulness", 0.8)
    faithfulness.judge_telemetry = _judge_telemetry(1800)
    record = CaseEvaluation(
        case=_case(),
        results=[relevancy, faithfulness],
        application_telemetry=_application_telemetry(),
    )

    application = record.application_telemetry
    assert application is not None
    assert application.latency_ms == 1240.5
    assert application.cost is None
    assert record.results[0].judge_telemetry is not None
    assert record.results[1].judge_telemetry is not None
    assert record.results[0].judge_telemetry.latency_ms == 2500
    assert record.results[1].judge_telemetry.latency_ms == 1800
    assert record.results[0].judge_telemetry.cost is not None
    assert record.results[0].score == 0.9


def test_wrong_telemetry_field_is_rejected() -> None:
    """Judge data cannot be attached where application data belongs."""

    with pytest.raises(ValidationError):
        CaseEvaluation.model_validate(
            {
                "case": {
                    "input": "What is Python?",
                    "actual_output": "A programming language.",
                },
                "judge_telemetry": {"latency_ms": 2500},
            }
        )
    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(
            {
                "metric": "answer_relevancy",
                "score": 0.9,
                "status": "passed",
                "reason": "The response addresses the question.",
                "application_telemetry": {"latency_ms": 1240.5},
            }
        )


def test_new_runs_default_to_schema_version_2() -> None:
    """New evaluation runs use schema version 2."""

    run = EvaluationRun(app_version="v2.0.0")

    assert run.schema_version == 2
    assert run.records == []


def test_saved_v1_run_still_loads(tmp_path: Path) -> None:
    """A version 1 snapshot without telemetry fields remains readable."""

    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(V1_RUN_PAYLOAD), encoding="utf-8")

    loaded = load_evaluation_run(path)

    assert loaded.schema_version == 1
    assert loaded.app_version == "v1.0.0"
    assert loaded.records[0].application_telemetry is None
    assert loaded.records[0].results[0].judge_telemetry is None
    assert loaded.records[0].results[0].status == EvaluationStatus.PASSED


def test_repository_v1_baseline_still_loads() -> None:
    """The checked-in version 1 baseline is still accepted."""

    loaded = load_evaluation_run(SAVED_V1_BASELINE)

    assert loaded.schema_version == 1
    assert loaded.dataset_name == "customer-support-tests"
    assert loaded.records[0].application_telemetry is None
    assert loaded.records[1].results[0].score == 0.0


def test_schema_version_2_round_trip_keeps_telemetry(
    tmp_path: Path,
) -> None:
    """Saving a version 2 run preserves separate telemetry values."""

    record = CaseEvaluation(
        case=_case(),
        results=[_result("answer_relevancy", 0.9)],
        application_telemetry=_application_telemetry(),
    )
    record.results[0].judge_telemetry = _judge_telemetry(2500)
    run = EvaluationRun(
        app_version="v2.0.0",
        dataset_name="telemetry-sample",
        records=[record],
    )
    path = save_evaluation_run(run, tmp_path / "runs" / "candidate.json")

    loaded = load_evaluation_run(path)
    application = loaded.records[0].application_telemetry
    judge = loaded.records[0].results[0].judge_telemetry

    assert loaded.schema_version == 2
    assert application is not None
    assert application.latency_ms == 1240.5
    assert application.usage is not None
    assert application.usage.total_tokens == 230
    assert application.cost is None
    assert application.request_id == "req-123"
    assert judge is not None
    assert judge.latency_ms == 2500
    assert judge.provider == "example-provider"
    assert judge.cost is not None
    assert judge.cost.amount_usd == Decimal("0.0042")
    assert loaded.records[0].results[0].score == 0.9


def test_schema_version_3_is_rejected(tmp_path: Path) -> None:
    """The loader still rejects a schema version it does not understand."""

    run = EvaluationRun(app_version="v2.0.0")
    path = save_evaluation_run(run, tmp_path / "future.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["schema_version"] = 3
    path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(ReportStorageError):
        load_evaluation_run(path)
