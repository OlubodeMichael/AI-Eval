"""Validation rules for application and judge telemetry."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    CostRecord,
    JudgeTelemetry,
    TokenUsage,
)


def test_missing_measurements_stay_unknown() -> None:
    """Absent latency, tokens, and cost stay unknown instead of zero."""

    application = ApplicationTelemetry()
    judge = JudgeTelemetry()
    usage = TokenUsage()

    assert application.latency_ms is None
    assert application.usage is None
    assert application.cost is None
    assert application.request_id is None
    assert application.trace_id is None
    assert judge.latency_ms is None
    assert judge.usage is None
    assert judge.cost is None
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None


def test_partial_application_telemetry_preserves_unknowns() -> None:
    """A trace can record latency without inventing token or cost data."""

    telemetry = ApplicationTelemetry(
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

    assert telemetry.source == "http_api"
    assert telemetry.model_name == "example-model"
    assert telemetry.latency_ms == 1240.5
    assert telemetry.usage is not None
    assert telemetry.usage.input_tokens == 150
    assert telemetry.usage.output_tokens == 80
    assert telemetry.usage.total_tokens == 230
    assert telemetry.cost is None
    assert telemetry.request_id == "req-123"
    assert telemetry.trace_id is None


def test_zero_is_a_real_measurement() -> None:
    """Zero latency or tokens is recorded; it is not treated as unknown."""

    telemetry = ApplicationTelemetry(
        latency_ms=0,
        usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
    )

    assert telemetry.latency_ms == 0
    assert telemetry.usage is not None
    assert telemetry.usage.input_tokens == 0


def test_token_counts_reject_invalid_numbers() -> None:
    """Token counts must be non-negative integers, not coerced values."""

    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-1)
    with pytest.raises(ValidationError):
        TokenUsage(output_tokens=1.5)
    with pytest.raises(ValidationError):
        TokenUsage(total_tokens=True)
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens="10")


def test_latency_rejects_negative_and_non_finite_values() -> None:
    """Latency cannot be negative, infinite, or NaN."""

    with pytest.raises(ValidationError):
        ApplicationTelemetry(latency_ms=-0.1)
    with pytest.raises(ValidationError):
        JudgeTelemetry(latency_ms=float("inf"))
    with pytest.raises(ValidationError):
        JudgeTelemetry(latency_ms=float("nan"))


def test_cost_record_uses_decimal_usd() -> None:
    """Money is stored as a non-negative Decimal in USD."""

    cost = CostRecord(
        amount_usd=Decimal("0.0042"),
        source="estimated",
        pricing_version="2026-12",
    )

    assert cost.amount_usd == Decimal("0.0042")
    assert isinstance(cost.amount_usd, Decimal)
    assert cost.source == "estimated"
    assert cost.currency == "USD"
    assert cost.pricing_version == "2026-12"


def test_cost_record_rejects_invalid_money() -> None:
    """Negative, non-finite, or non-USD charges are rejected."""

    with pytest.raises(ValidationError):
        CostRecord(amount_usd=Decimal("-0.01"), source="estimated")
    with pytest.raises(ValidationError):
        CostRecord(amount_usd=Decimal("NaN"), source="provider_reported")
    with pytest.raises(ValidationError):
        CostRecord(
            amount_usd=Decimal("1.00"),
            source="provider_reported",
            currency="EUR",
        )
    with pytest.raises(ValidationError):
        CostRecord(amount_usd=Decimal("1.00"), source="guessed")


def test_application_and_judge_telemetry_stay_separate() -> None:
    """Application and judge records keep their own identity fields."""

    application = ApplicationTelemetry(provider="example-provider")
    judge = JudgeTelemetry(
        model_name="judge-model",
        provider="example-provider",
        latency_ms=2500,
        usage=TokenUsage(input_tokens=600, output_tokens=120),
    )

    assert application.provider == "example-provider"
    assert application.model_name is None
    assert judge.provider == "example-provider"
    assert judge.latency_ms == 2500
    assert "request_id" not in JudgeTelemetry.model_fields
    assert "source" not in JudgeTelemetry.model_fields
    with pytest.raises(ValidationError):
        JudgeTelemetry(request_id="req-123", trace_id="trace-1")


def test_unknown_source_and_extra_fields_are_rejected() -> None:
    """Telemetry records only accept known sources and declared fields."""

    with pytest.raises(ValidationError):
        ApplicationTelemetry(source="openai")
    with pytest.raises(ValidationError):
        ApplicationTelemetry(region="us-east-1")
    with pytest.raises(ValidationError):
        TokenUsage(cached_tokens=4)
    with pytest.raises(ValidationError):
        CostRecord(
            amount_usd=Decimal("1.00"),
            source="estimated",
            note="rounded",
        )


def test_text_fields_strip_whitespace() -> None:
    """Surrounding whitespace is removed from identifiers and labels."""

    application = ApplicationTelemetry(
        source="http_api",
        model_name="  example-model  ",
        request_id=" req-123 ",
        trace_id=" trace-9 ",
    )
    judge = JudgeTelemetry(
        model_name=" judge-model ",
        provider=" example-provider ",
    )
    cost = CostRecord(
        amount_usd=Decimal(0),
        source="provider_reported",
        pricing_version=" 2026-12 ",
    )

    assert application.source == "http_api"
    assert application.model_name == "example-model"
    assert application.request_id == "req-123"
    assert application.trace_id == "trace-9"
    assert judge.model_name == "judge-model"
    assert judge.provider == "example-provider"
    assert cost.pricing_version == "2026-12"
    restored = ApplicationTelemetry.model_validate_json(
        application.model_dump_json()
    )
    assert restored.cost is None
    assert restored.usage is None
