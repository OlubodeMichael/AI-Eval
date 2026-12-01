"""Offline tests for the dated pricing registry."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE = _ROOT / "config" / "pricing.example.json"
_AS_OF = date(2026, 12, 1)


def test_example_registry_returns_the_exact_historical_price() -> None:
    """The sample list prices one fictional provider and model."""

    registry = PricingRegistry.model_validate_json(_EXAMPLE.read_text())
    price = registry.price_for("demo-provider", "demo-application", _AS_OF)

    assert price is not None
    assert price.input_usd_per_1m_tokens == Decimal(2)
    assert price.output_usd_per_1m_tokens == Decimal(8)
    assert price.pricing_version == "example-2026-01-01"
    assert isinstance(price.input_usd_per_1m_tokens, Decimal)


def test_registry_selects_the_newest_rate_on_or_before_the_date() -> None:
    """A later rate does not apply before its effective date."""

    registry = PricingRegistry(
        entries=[
            _price(effective_from=date(2026, 1, 1), rate="2"),
            _price(effective_from=date(2026, 6, 1), rate="3"),
        ]
    )

    january = registry.price_for("demo-provider", "demo-application", date(2026, 3, 1))
    june = registry.price_for("demo-provider", "demo-application", date(2026, 6, 1))
    before = registry.price_for("demo-provider", "demo-application", date(2025, 12, 1))

    assert january is not None
    assert january.input_usd_per_1m_tokens == Decimal(2)
    assert june is not None
    assert june.input_usd_per_1m_tokens == Decimal(3)
    assert before is None


def test_registry_does_not_reuse_another_provider_or_model() -> None:
    """The same model name at another provider has no shared price."""

    registry = PricingRegistry(entries=[_price()])

    assert registry.price_for("other-provider", "demo-application", _AS_OF) is None
    assert registry.price_for("demo-provider", "other-model", _AS_OF) is None


def test_registry_rejects_duplicate_and_invalid_rates() -> None:
    """Conflicting dates, floats, and negative rates are not stored."""

    with pytest.raises(ValidationError):
        PricingRegistry(entries=[_price(), _price(rate="9")])
    with pytest.raises(ValidationError):
        ModelPricing(
            provider="demo-provider",
            model_name="demo-application",
            input_usd_per_1m_tokens=2.5,
            output_usd_per_1m_tokens="8",
            effective_from=_AS_OF,
            pricing_version="example",
        )
    with pytest.raises(ValidationError):
        _price(rate="-1")


def _price(
    effective_from: date = date(2026, 1, 1),
    rate: str = "2",
) -> ModelPricing:
    """Return one fictional text-token rate."""

    return ModelPricing(
        provider="demo-provider",
        model_name="demo-application",
        input_usd_per_1m_tokens=rate,
        output_usd_per_1m_tokens="8",
        effective_from=effective_from,
        pricing_version="example-2026-01-01",
    )
