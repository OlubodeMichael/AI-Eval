"""One coverage-aware report for quality, latency, tokens, and cost.

This layer combines the Day 1-5 telemetry summaries. It never treats a
missing measurement as zero:

* Application latency and judge latency stay separate.
* ``completed_pass_rate`` is the share of completed metric checks that
  passed. It is not an end-to-end accuracy score.
* Quality is compared per metric, never averaged across unrelated metrics.
* Each provider/model pair is its own group. Two vendors that use the same
  model name never share a price unless each has its own matching rate.
* Cost subtotals can be partial. ``complete_total_usd`` is set only when
  every counted operation has a cost. Judge calls that were never
  instrumented are invisible here, so judge cost is never full eval spend.
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.cost import (
    CombinedCost,
    CostCoverage,
    attach_cost_estimates,
    build_cost_report,
)
from ai_eval.telemetry.latency import (
    LatencyReport,
    LatencySummary,
    build_latency_report,
)
from ai_eval.telemetry.pricing import PricingRegistry
from ai_eval.telemetry.usage import UsageSummary, build_usage_report

_COMPLETED = {EvaluationStatus.PASSED, EvaluationStatus.FAILED}
# Only used to satisfy CostReport.as_of when no pricing date was given.
_NO_PRICING_DATE = date.min
ModelKey = tuple[str | None, str | None]


class QualitySummary(BaseModel):
    """Metric outcomes for the whole run."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=0)
    total_results: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped: int = Field(ge=0)
    errors: int = Field(ge=0)
    completed: int = Field(ge=0)
    completed_pass_rate: float | None = None


class MetricQuality(BaseModel):
    """Outcomes for one metric produced by one provider/model's answers."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    provider: str | None
    model_name: str | None
    results: int = Field(ge=0)
    completed: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped: int = Field(ge=0)
    errors: int = Field(ge=0)
    pass_rate: float | None = None
    average_score: float | None = None


class ModelPerformance(BaseModel):
    """Application latency, tokens, and cost for one provider/model pair."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None
    model_name: str | None
    requests: int = Field(ge=0)
    latency: LatencySummary
    usage: UsageSummary
    cost: CostCoverage
    avg_input_tokens: float | None = None
    avg_output_tokens: float | None = None
    cost_per_request_usd: Decimal | None = None


class PerformanceUsage(BaseModel):
    """Observed application and judge tokens, kept apart."""

    model_config = ConfigDict(extra="forbid")

    application: UsageSummary
    judges: UsageSummary


class PerformanceCosts(BaseModel):
    """Known application and judge costs, plus a combined view."""

    model_config = ConfigDict(extra="forbid")

    application: CostCoverage
    judges: CostCoverage
    combined: CombinedCost


class PerformanceReport(BaseModel):
    """Aggregate statistics only. No prompt or response text is stored."""

    model_config = ConfigDict(extra="forbid")

    pricing_as_of: date | None
    pricing_applied: bool
    quality: QualitySummary
    latency: LatencyReport
    usage: PerformanceUsage
    costs: PerformanceCosts
    models: list[ModelPerformance]
    quality_by_metric: list[MetricQuality]
    coverage_warnings: list[str]

    def metrics(self) -> list[str]:
        """Return the distinct metric names in report order."""

        return sorted({item.metric for item in self.quality_by_metric})


def build_performance_report(
    records: Sequence[CaseEvaluation],
    pricing_as_of: date | None = None,
    pricing: PricingRegistry | None = None,
    default_application_provider: str | None = None,
) -> tuple[list[CaseEvaluation], PerformanceReport]:
    """Return enriched deep copies and one aggregate report.

    ``records`` is never modified. Estimates are attached to the copies
    only where provider, model, input and output tokens, and an applicable
    price all exist. Recorded costs are never replaced.
    """

    if pricing is not None and pricing_as_of is None:
        raise ValueError("pricing_as_of is required when pricing is supplied.")
    if pricing is None:
        enriched = [record.model_copy(deep=True) for record in records]
    else:
        assert pricing_as_of is not None  # narrowed by the check above
        enriched = attach_cost_estimates(
            records,
            pricing,
            pricing_as_of,
            default_application_provider,
        )
    report = _report(enriched, pricing_as_of, pricing is not None)
    return enriched, report


def _report(
    records: Sequence[CaseEvaluation],
    pricing_as_of: date | None,
    pricing_applied: bool,
) -> PerformanceReport:
    """Assemble the report from already-enriched records."""

    usage = build_usage_report(records)
    costs = build_cost_report(records, pricing_as_of or _NO_PRICING_DATE)
    report = PerformanceReport(
        pricing_as_of=pricing_as_of,
        pricing_applied=pricing_applied,
        quality=_quality(records),
        latency=build_latency_report(records),
        usage=PerformanceUsage(
            application=usage.application,
            judges=usage.judges,
        ),
        costs=PerformanceCosts(
            application=costs.application,
            judges=costs.judges,
            combined=costs.combined,
        ),
        models=_models(records),
        quality_by_metric=_quality_by_metric(records),
        coverage_warnings=[],
    )
    report.coverage_warnings = _warnings(records, report)
    return report


# --------------------------------- Quality ----------------------------------


def _quality(records: Sequence[CaseEvaluation]) -> QualitySummary:
    """Count outcomes across every metric result."""

    statuses = [result.status for record in records for result in record.results]
    passed = statuses.count(EvaluationStatus.PASSED)
    failed = statuses.count(EvaluationStatus.FAILED)
    completed = passed + failed
    return QualitySummary(
        total_cases=len(records),
        total_results=len(statuses),
        passed=passed,
        failed=failed,
        skipped=statuses.count(EvaluationStatus.SKIPPED),
        errors=statuses.count(EvaluationStatus.ERROR),
        completed=completed,
        completed_pass_rate=_ratio(passed, completed),
    )


def _quality_by_metric(records: Sequence[CaseEvaluation]) -> list[MetricQuality]:
    """Group results by metric and the provider/model that answered."""

    groups: dict[tuple[str, str | None, str | None], list] = {}
    for record in records:
        provider, model_name = _model_key(record)
        for result in record.results:
            groups.setdefault((result.metric, provider, model_name), []).append(
                result
            )
    rows = [
        _metric_row(metric, provider, model_name, results)
        for (metric, provider, model_name), results in groups.items()
    ]
    return sorted(
        rows,
        key=lambda row: (row.metric, row.provider or "", row.model_name or ""),
    )


def _metric_row(
    metric: str,
    provider: str | None,
    model_name: str | None,
    results: Sequence,
) -> MetricQuality:
    """Summarize one metric for one provider/model group."""

    statuses = [result.status for result in results]
    passed = statuses.count(EvaluationStatus.PASSED)
    failed = statuses.count(EvaluationStatus.FAILED)
    scores = [
        result.score
        for result in results
        if result.status in _COMPLETED and result.score is not None
    ]
    return MetricQuality(
        metric=metric,
        provider=provider,
        model_name=model_name,
        results=len(results),
        completed=passed + failed,
        passed=passed,
        failed=failed,
        skipped=statuses.count(EvaluationStatus.SKIPPED),
        errors=statuses.count(EvaluationStatus.ERROR),
        pass_rate=_ratio(passed, passed + failed),
        average_score=sum(scores) / len(scores) if scores else None,
    )


# ------------------------------ Model groups --------------------------------


def _models(records: Sequence[CaseEvaluation]) -> list[ModelPerformance]:
    """Summarize application telemetry per provider/model pair."""

    groups: dict[ModelKey, list[CaseEvaluation]] = {}
    for record in records:
        groups.setdefault(_model_key(record), []).append(record)
    rows = [
        _model_row(provider, model_name, group)
        for (provider, model_name), group in groups.items()
    ]
    return sorted(rows, key=lambda row: (row.provider or "", row.model_name or ""))


def _model_row(
    provider: str | None,
    model_name: str | None,
    records: Sequence[CaseEvaluation],
) -> ModelPerformance:
    """Reuse the Day 3-5 summaries on one group's records."""

    usage = build_usage_report(records).application
    cost = build_cost_report(records, _NO_PRICING_DATE).application
    requests = len(records)
    return ModelPerformance(
        provider=provider,
        model_name=model_name,
        requests=requests,
        latency=build_latency_report(records).application,
        usage=usage,
        cost=cost,
        avg_input_tokens=_full_average(
            usage.input_tokens, usage.input_observations, requests
        ),
        avg_output_tokens=_full_average(
            usage.output_tokens, usage.output_observations, requests
        ),
        cost_per_request_usd=_cost_per_request(cost),
    )


def _model_key(record: CaseEvaluation) -> ModelKey:
    """Return the recorded provider/model identity, or unknowns."""

    telemetry = record.application_telemetry
    if telemetry is None:
        return None, None
    return _text(telemetry.provider), _text(telemetry.model_name)


def _full_average(total: int | None, observed: int, requests: int) -> float | None:
    """Average only when every request in the group reported the count."""

    if total is None or requests == 0 or observed != requests:
        return None
    return total / requests


def _cost_per_request(cost: CostCoverage) -> Decimal | None:
    """Return a per-request cost only when every request has a cost."""

    if cost.requests == 0 or cost.priced_operations != cost.requests:
        return None
    if cost.known_subtotal_usd is None:
        return None
    return cost.known_subtotal_usd / cost.requests


# -------------------------------- Coverage ----------------------------------


def _warnings(
    records: Sequence[CaseEvaluation],
    report: PerformanceReport,
) -> list[str]:
    """Explain every gap that keeps a number partial or unavailable."""

    if not records:
        return ["No records to summarize."]
    requests = len(records)
    warnings: list[str] = []
    _gap(warnings, requests - report.latency.application.count, requests,
         "have no recorded application latency")
    unidentified = sum(
        1 for record in records if None in _model_key(record)
    )
    _gap(warnings, unidentified, requests,
         "have no complete provider/model identity and are grouped as unknown")
    both = sum(1 for record in records if _has_both_token_counts(record))
    _gap(warnings, requests - both, requests,
         "have no complete input/output token usage")
    app_cost = report.costs.application
    _gap(warnings, requests - app_cost.priced_operations, requests,
         "have no cost (no reported cost and no matching price)")
    if not report.pricing_applied:
        warnings.append(
            "No pricing registry was supplied; only costs already stored on "
            "the records are counted."
        )
    warnings.extend(_quality_warnings(report.quality))
    warnings.append(_judge_warning(report))
    return warnings


def _gap(warnings: list[str], missing: int, requests: int, text: str) -> None:
    """Add one 'n of N application requests ...' line when something is missing."""

    if missing > 0:
        warnings.append(f"{missing} of {requests} application requests {text}.")


def _has_both_token_counts(record: CaseEvaluation) -> bool:
    """Return whether input and output tokens were both reported."""

    telemetry = record.application_telemetry
    if telemetry is None or telemetry.usage is None:
        return False
    usage = telemetry.usage
    return usage.input_tokens is not None and usage.output_tokens is not None


def _quality_warnings(quality: QualitySummary) -> list[str]:
    """Say which results were left out of the pass rate."""

    left_out = quality.skipped + quality.errors
    if left_out == 0:
        return []
    message = (
        f"{quality.skipped} skipped and {quality.errors} error results are "
        "excluded from the completed pass rate; they are not failures."
    )
    return [message]


def _judge_warning(report: PerformanceReport) -> str:
    """Remind readers that judge cost only covers instrumented calls."""

    judges = report.costs.judges
    return (
        f"Judge cost covers {judges.priced_operations} of {judges.requests} "
        "instrumented judge calls. Judge calls without telemetry are not "
        "visible here, so this is not total evaluation spend."
    )


def _ratio(part: int, whole: int) -> float | None:
    """Return part/whole, or None when nothing was counted."""

    if whole == 0:
        return None
    return round(part / whole, 4)


def _text(value: str | None) -> str | None:
    """Return stripped text, or None when the value is blank."""

    if value is None or not value.strip():
        return None
    return value.strip()
