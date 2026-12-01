"""Estimate costs for records using a caller-supplied price list.

The route does not fetch live prices. A deployment that accepts price lists
from callers must decide which lists it trusts.
"""

from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from ai_eval.api.http_routes import AccessDep
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.cost import CostReport, attach_cost_estimates, build_cost_report
from ai_eval.telemetry.pricing import PricingRegistry

router = APIRouter(
    prefix="/api/v2/telemetry/cost",
    tags=["telemetry"],
)


class CostSummaryRequest(BaseModel):
    """Records and the dated price list used to estimate their cost."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    records: list[CaseEvaluation]
    pricing: PricingRegistry
    pricing_as_of: date
    default_application_provider: str | None = None


class CostSummaryResponse(BaseModel):
    """The cost report and records with per-request estimates attached."""

    model_config = ConfigDict(extra="forbid")

    report: CostReport
    records: list[CaseEvaluation]


@router.post("/summary", response_model=CostSummaryResponse)
def summarize_cost(
    body: CostSummaryRequest,
    _: AccessDep,
) -> CostSummaryResponse:
    """Estimate missing costs and return coverage for the supplied records."""

    enriched = attach_cost_estimates(
        body.records,
        body.pricing,
        body.pricing_as_of,
        body.default_application_provider,
    )
    return CostSummaryResponse(
        report=build_cost_report(enriched, body.pricing_as_of),
        records=enriched,
    )
