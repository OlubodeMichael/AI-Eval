"""Offline tests: real LLM metadata flows into tokens and cost.

No OpenAI request is made. Fakes stand in for DeepEval metrics and the
OpenAI client, but they report usage through the same hooks the real
libraries use.
"""

from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ai_eval.adapters.http_adapter import collect_outputs
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import evaluate_answer_relevancy
from ai_eval.evaluators.judge_usage import UsageTrackingOpenAIModel
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.parallel import run_evaluations_concurrent
from ai_eval.telemetry.catalog_pricing import with_catalog_prices
from ai_eval.telemetry.cost import attach_cost_estimates, build_cost_report
from ai_eval.telemetry.models import JudgeTelemetry
from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry
from examples import demo_fastapi_ai
from tests.test_http_connector import _prompt, _settings

AS_OF = date(2026, 12, 1)
CASE = EvaluationCase(input="What is Python?", actual_output="A language.")


def test_tracking_model_sums_every_reported_call() -> None:
    model = UsageTrackingOpenAIModel("gpt-4.1")
    assert model.usage() is None

    model.calculate_cost(100, 20)
    model.calculate_cost(50, 10)

    usage = model.usage()
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (150, 30, 180)


def test_missing_counts_make_usage_unknown() -> None:
    model = UsageTrackingOpenAIModel("gpt-4.1")
    model.calculate_cost(100, 20)
    model.calculate_cost(None, None)

    assert model.usage() is None


@pytest.fixture
def fake_relevancy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A metric that calls its judge model twice, like DeepEval does."""

    class FakeMetric:
        def __init__(self, model: UsageTrackingOpenAIModel, **_: object) -> None:
            self.model = model
            self.score: float | None = None
            self.reason: str | None = None

        def measure(self, test_case: object) -> None:
            self.model.calculate_cost(120, 30)
            self.model.calculate_cost(80, 10)
            self.score, self.reason = 0.9, "Relevant."

    monkeypatch.setattr(
        "ai_eval.evaluators.deepeval_adapter.AnswerRelevancyMetric", FakeMetric
    )


def test_judge_result_carries_model_and_tokens(fake_relevancy: None) -> None:
    result = evaluate_answer_relevancy(CASE)

    assert result.status == EvaluationStatus.PASSED
    telemetry = result.judge_telemetry
    assert telemetry.provider == "openai"
    assert telemetry.model_name == "gpt-4.1"
    assert telemetry.usage.input_tokens == 200
    assert telemetry.usage.output_tokens == 40


def test_judge_tokens_are_priced_from_the_catalog(fake_relevancy: None) -> None:
    records = run_evaluations_concurrent(
        [CASE],
        {"answer_relevancy": evaluate_answer_relevancy},
        judge_metrics={"answer_relevancy"},
    )

    registry = with_catalog_prices(None, records, AS_OF)
    report = build_cost_report(attach_cost_estimates(records, registry, AS_OF), AS_OF)

    # gpt-4.1 at $2 / $8 per million: 200 * 2e-6 + 40 * 8e-6
    assert report.judges.known_subtotal_usd == Decimal("0.00072")
    assert records[0].results[0].judge_telemetry.latency_ms is not None


def test_configured_price_wins_over_the_catalog() -> None:
    mine = ModelPricing(
        provider="openai",
        model_name="gpt-4.1",
        input_usd_per_1m_tokens=Decimal(1),
        output_usd_per_1m_tokens=Decimal(1),
        effective_from=date(2026, 1, 1),
        pricing_version="contract",
    )
    records = [CaseEvaluation(case=CASE, results=[EvaluationResult(
        metric="answer_relevancy",
        score=1,
        status=EvaluationStatus.PASSED,
        reason="ok",
        judge_telemetry=JudgeTelemetry(provider="openai", model_name="gpt-4.1"),
    )])]

    registry = with_catalog_prices(PricingRegistry(entries=[mine]), records, AS_OF)

    assert registry.price_for("openai", "gpt-4.1", AS_OF).pricing_version == "contract"
    assert len(registry.entries) == 1


def test_demo_app_returns_metadata_the_connector_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(
                model="gpt-4.1-mini-2025-04-14",
                choices=[SimpleNamespace(message=SimpleNamespace(content="A language."))],
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            )

    monkeypatch.setenv("DEMO_AI_MODEL", "gpt-4.1-mini")
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    collected = collect_outputs([_prompt()], _settings(), TestClient(demo_fastapi_ai.app))

    telemetry = collected.captured[0].application_telemetry
    assert telemetry.provider == "openai"
    assert telemetry.model_name == "gpt-4.1-mini-2025-04-14"
    assert telemetry.usage.input_tokens == 1000
    records = run_evaluations_concurrent([collected.captured[0].case], {})
    records[0].application_telemetry = telemetry
    registry = with_catalog_prices(None, records, AS_OF)
    report = build_cost_report(attach_cost_estimates(records, registry, AS_OF), AS_OF)
    # gpt-4.1-mini at $0.40 / $1.60 per million
    assert report.application.known_subtotal_usd == Decimal("0.0012")
