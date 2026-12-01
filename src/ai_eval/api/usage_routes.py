"""Summarize token usage already stored on evaluation records.

This route does not call a model provider. It reads the records in the
request and applies the same optional access key as the HTTP connector.
"""

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from ai_eval.api.http_routes import AccessDep
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.usage import UsageReport, build_usage_report

router = APIRouter(
    prefix="/api/v2/telemetry/usage",
    tags=["telemetry"],
)


class UsageSummaryRequest(BaseModel):
    """Evaluation records whose token metadata should be summarized."""

    model_config = ConfigDict(extra="forbid")

    records: list[CaseEvaluation]


@router.post("/summary", response_model=UsageReport)
def summarize_usage(
    body: UsageSummaryRequest,
    _: AccessDep,
) -> UsageReport:
    """Return separate application and judge usage for the supplied records."""

    return build_usage_report(body.records)
