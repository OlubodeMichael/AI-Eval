"""Estimate USD cost from observed input and output tokens.

A provider-reported cost is kept as-is. An estimate is added only when the
provider, exact model, applicable price, and both token counts are known.
Application costs and judge costs stay on their own telemetry.
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_eval.evaluators.models import EvaluationResult
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import CostRecord, TokenUsage
from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry

_TOKENS_PER_MILLION = Decimal(1000000)
CostRole = Literal["application", "judge"]


class CostCoverage(BaseModel):
    """Known costs for one group of operations."""

    model_config = ConfigDict(extra="forbid")

    requests: int = Field(ge=0)
    priced_operations: int = Field(ge=0)
    provider_reported: int = Field(ge=0)
    estimated: int = Field(ge=0)
    known_subtotal_usd: Decimal | None = None


class CombinedCost(BaseModel):
    """Known subtotal, plus a full total only when every operation is priced."""

    model_config = ConfigDict(extra="forbid")

    requests: int = Field(ge=0)
    priced_operations: int = Field(ge=0)
    known_subtotal_usd: Decimal | None = None
    complete_total_usd: Decimal | None = None


class ModelCost(BaseModel):
    """Cost coverage for one provider, model, and operation kind."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None
    model_name: str | None
    role: CostRole
    coverage: CostCoverage


class CaseCost(BaseModel):
    """Application and judge costs for one evaluation case."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    input: str
    application: CostCoverage
    judges: CostCoverage


class CostReport(BaseModel):
    """Separate application and judge costs for one pricing date."""

    model_config = ConfigDict(extra="forbid")

    as_of: date
    application: CostCoverage
    judges: CostCoverage
    combined: CombinedCost
    by_model: list[ModelCost]
    by_case: list[CaseCost]


def estimate_text_cost(
    usage: TokenUsage | None,
    price: ModelPricing | None,
) -> CostRecord | None:
    """Price uncached text tokens. A total count alone is not enough."""

    if usage is None or price is None:
        return None
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    amount = _token_cost(usage.input_tokens, price.input_usd_per_1m_tokens)
    amount += _token_cost(usage.output_tokens, price.output_usd_per_1m_tokens)
    return CostRecord(
        amount_usd=amount,
        source="estimated",
        pricing_version=price.pricing_version,
    )


def attach_cost_estimates(
    records: Sequence[CaseEvaluation],
    registry: PricingRegistry,
    as_of: date,
    default_application_provider: str | None = None,
) -> list[CaseEvaluation]:
    """Return copies with estimates added where a recorded cost is absent."""

    copies = [record.model_copy(deep=True) for record in records]
    for record in copies:
        _price_application(record, registry, as_of, default_application_provider)
        record.results = [
            _price_result(result, registry, as_of) for result in record.results
        ]
    return copies


def build_cost_report(
    records: Sequence[CaseEvaluation],
    as_of: date,
) -> CostReport:
    """Summarize costs already stored on application and judge telemetry."""

    application = _coverage(_application_costs(records))
    judges = _coverage(_judge_costs(records))
    return CostReport(
        as_of=as_of,
        application=application,
        judges=judges,
        combined=_combined(application, judges),
        by_model=_costs_by_model(records),
        by_case=_costs_by_case(records),
    )


def _token_cost(tokens: int, usd_per_million: Decimal) -> Decimal:
    """Return the decimal cost of one token component."""

    return Decimal(tokens) * usd_per_million / _TOKENS_PER_MILLION


def _price_application(
    record: CaseEvaluation,
    registry: PricingRegistry,
    as_of: date,
    default_provider: str | None,
) -> None:
    """Attach an application estimate without replacing a recorded cost."""

    telemetry = record.application_telemetry
    if telemetry is None or telemetry.cost is not None:
        return
    provider = _text(telemetry.provider) or _text(default_provider)
    model_name = _text(telemetry.model_name)
    estimate = _estimate_for(registry, as_of, provider, model_name, telemetry.usage)
    if estimate is None:
        return
    record.application_telemetry = telemetry.model_copy(update={"cost": estimate})


def _price_result(
    result: EvaluationResult,
    registry: PricingRegistry,
    as_of: date,
) -> EvaluationResult:
    """Attach a judge estimate without replacing a recorded cost."""

    telemetry = result.judge_telemetry
    if telemetry is None or telemetry.cost is not None:
        return result
    estimate = _estimate_for(
        registry,
        as_of,
        _text(telemetry.provider),
        _text(telemetry.model_name),
        telemetry.usage,
    )
    if estimate is None:
        return result
    updated = telemetry.model_copy(update={"cost": estimate})
    return result.model_copy(update={"judge_telemetry": updated})


def _estimate_for(
    registry: PricingRegistry,
    as_of: date,
    provider: str | None,
    model_name: str | None,
    usage: TokenUsage | None,
) -> CostRecord | None:
    """Look up an exact rate and price both token components."""

    if provider is None or model_name is None:
        return None
    return estimate_text_cost(usage, registry.price_for(provider, model_name, as_of))


def _text(value: str | None) -> str | None:
    """Return stripped text, or None when the identity is blank."""

    if value is None or not value.strip():
        return None
    return value.strip()


def _application_costs(
    records: Sequence[CaseEvaluation],
) -> list[CostRecord | None]:
    """Return one cost slot for every application request."""

    costs: list[CostRecord | None] = []
    for record in records:
        telemetry = record.application_telemetry
        if telemetry is None:
            costs.append(None)
            continue
        costs.append(telemetry.cost)
    return costs


def _judge_costs(records: Sequence[CaseEvaluation]) -> list[CostRecord | None]:
    """Return one cost slot for every result that has judge telemetry."""

    return [
        result.judge_telemetry.cost
        for record in records
        for result in record.results
        if result.judge_telemetry is not None
    ]


def _costs_by_model(records: Sequence[CaseEvaluation]) -> list[ModelCost]:
    """Group costs by role, provider, and model without combining roles."""

    groups: dict[tuple[CostRole, str | None, str | None], list[CostRecord | None]] = {}
    for record in records:
        _add_application_cost(groups, record)
        _add_judge_costs(groups, record)
    return [
        ModelCost(
            provider=provider,
            model_name=model_name,
            role=role,
            coverage=_coverage(costs),
        )
        for (role, provider, model_name), costs in groups.items()
    ]


def _add_application_cost(
    groups: dict[tuple[CostRole, str | None, str | None], list[CostRecord | None]],
    record: CaseEvaluation,
) -> None:
    """Add one application operation to its provider and model group."""

    telemetry = record.application_telemetry
    provider = None if telemetry is None else _text(telemetry.provider)
    model_name = None if telemetry is None else _text(telemetry.model_name)
    cost = None if telemetry is None else telemetry.cost
    _add_cost(groups, "application", provider, model_name, cost)


def _add_judge_costs(
    groups: dict[tuple[CostRole, str | None, str | None], list[CostRecord | None]],
    record: CaseEvaluation,
) -> None:
    """Add each judged metric to its own provider and model group."""

    for result in record.results:
        telemetry = result.judge_telemetry
        if telemetry is None:
            continue
        _add_cost(
            groups,
            "judge",
            _text(telemetry.provider),
            _text(telemetry.model_name),
            telemetry.cost,
        )


def _add_cost(
    groups: dict[tuple[CostRole, str | None, str | None], list[CostRecord | None]],
    role: CostRole,
    provider: str | None,
    model_name: str | None,
    cost: CostRecord | None,
) -> None:
    """Append one operation to a role, provider, and model group."""

    groups.setdefault((role, provider, model_name), []).append(cost)


def _costs_by_case(records: Sequence[CaseEvaluation]) -> list[CaseCost]:
    """Summarize each case without mixing its two cost sources."""

    return [
        CaseCost(
            index=index,
            input=record.case.input,
            application=_coverage(_application_costs([record])),
            judges=_coverage(_judge_costs([record])),
        )
        for index, record in enumerate(records)
    ]


def _coverage(costs: Sequence[CostRecord | None]) -> CostCoverage:
    """Sum known amounts and count how each amount was obtained."""

    known = [cost for cost in costs if cost is not None]
    reported = sum(1 for cost in known if cost.source == "provider_reported")
    estimated = sum(1 for cost in known if cost.source == "estimated")
    return CostCoverage(
        requests=len(costs),
        priced_operations=len(known),
        provider_reported=reported,
        estimated=estimated,
        known_subtotal_usd=_sum_or_none(known),
    )


def _combined(application: CostCoverage, judges: CostCoverage) -> CombinedCost:
    """Add the two known subtotals, and hide a full total while any cost is missing."""

    requests = application.requests + judges.requests
    priced = application.priced_operations + judges.priced_operations
    known = _add_known(application.known_subtotal_usd, judges.known_subtotal_usd)
    complete = known if requests > 0 and priced == requests else None
    return CombinedCost(
        requests=requests,
        priced_operations=priced,
        known_subtotal_usd=known,
        complete_total_usd=complete,
    )


def _sum_or_none(costs: Sequence[CostRecord]) -> Decimal | None:
    """Return a known subtotal, or None when no operation had a cost."""

    if not costs:
        return None
    return sum((cost.amount_usd for cost in costs), Decimal(0))


def _add_known(left: Decimal | None, right: Decimal | None) -> Decimal | None:
    """Add two subtotals without treating a missing side as zero."""

    if left is None:
        return right
    if right is None:
        return left
    return left + right
