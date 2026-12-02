"""OpenAI text-token rates from DeepEval's bundled model catalog.

These are DeepEval's list prices for a model name, labelled with the
DeepEval version they came from. Only ``openai`` models that appear in the
run are added, and an entry you configured yourself always wins.
"""

import re
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from importlib.metadata import version

from deepeval.models.llms.constants import OPENAI_MODELS_DATA

from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry

CATALOG_PROVIDER = "openai"
_PER_MILLION = Decimal(1_000_000)
_RATE_STEP = Decimal("0.0001")
_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def openai_catalog_price(model_name: str, effective_from: date) -> ModelPricing | None:
    """Return DeepEval's listed rate for one OpenAI model, if it has one.

    A dated snapshot such as ``gpt-4.1-2025-04-14`` falls back to the rate
    for ``gpt-4.1``. The entry keeps the exact name the provider reported.
    """

    data = OPENAI_MODELS_DATA.get(model_name)
    if not data.input_price or not data.output_price:
        data = OPENAI_MODELS_DATA.get(_SNAPSHOT_SUFFIX.sub("", model_name))
    if not data.input_price or not data.output_price:
        return None
    return ModelPricing(
        provider=CATALOG_PROVIDER,
        model_name=model_name,
        input_usd_per_1m_tokens=_per_million(data.input_price),
        output_usd_per_1m_tokens=_per_million(data.output_price),
        effective_from=effective_from,
        pricing_version=f"deepeval-{version('deepeval')}-catalog",
    )


def with_catalog_prices(
    registry: PricingRegistry | None,
    records: Sequence[CaseEvaluation],
    as_of: date,
) -> PricingRegistry:
    """Add catalog rates for OpenAI models in the run that have no rate yet."""

    entries = list(registry.entries) if registry is not None else []
    current = PricingRegistry(entries=entries)
    for model_name in sorted(_openai_models(records)):
        if current.price_for(CATALOG_PROVIDER, model_name, as_of) is not None:
            continue
        price = openai_catalog_price(model_name, as_of)
        if price is not None:
            entries.append(price)
    return PricingRegistry(entries=entries)


def _openai_models(records: Sequence[CaseEvaluation]) -> set[str]:
    """Model names the run attributes to OpenAI, app or judge."""

    names: set[str] = set()
    for record in records:
        app = record.application_telemetry
        if app and app.provider == CATALOG_PROVIDER and app.model_name:
            names.add(app.model_name)
        for result in record.results:
            judge = result.judge_telemetry
            if judge and judge.provider == CATALOG_PROVIDER and judge.model_name:
                names.add(judge.model_name)
    return names


def _per_million(per_token: float) -> Decimal:
    """Convert a float per-token price to an exact per-million rate."""

    return (Decimal(repr(per_token)) * _PER_MILLION).quantize(_RATE_STEP).normalize()
