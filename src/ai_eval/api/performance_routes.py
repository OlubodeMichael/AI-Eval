"""Aggregate performance analytics for a bounded list of records.

The response contains statistics only: no case inputs, outputs, context, or
credentials. The caller may supply a pricing registry. A shared deployment
must decide whose pricing it trusts and protect the route with the access
key and network controls.
"""

from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_eval.api.http_routes import AccessDep
from ai_eval.reporting.performance import (
    PerformanceReport,
    build_performance_report,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.pricing import PricingRegistry

MAX_PERFORMANCE_RECORDS = 500

router = APIRouter(
    prefix="/api/v2/analytics/performance",
    tags=["analytics"],
)


class PerformanceSummaryRequest(BaseModel):
    """Records, plus an optional dated price list."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    records: list[CaseEvaluation] = Field(
        min_length=1,
        max_length=MAX_PERFORMANCE_RECORDS,
    )
    pricing: PricingRegistry | None = None
    pricing_as_of: date | None = None
    default_application_provider: str | None = None

    @model_validator(mode="after")
    def require_pricing_date(self) -> "PerformanceSummaryRequest":
        """A price list is only meaningful with the date of the run."""

        if self.pricing is not None and self.pricing_as_of is None:
            raise ValueError("pricing_as_of is required when pricing is supplied.")
        return self


@router.post("/summary", response_model=PerformanceReport)
def summarize_performance(
    body: PerformanceSummaryRequest,
    _: AccessDep,
) -> PerformanceReport:
    """Return quality, latency, token, and cost aggregates."""

    _enriched, report = build_performance_report(
        body.records,
        pricing_as_of=body.pricing_as_of,
        pricing=body.pricing,
        default_application_provider=body.default_application_provider,
    )
    return report
