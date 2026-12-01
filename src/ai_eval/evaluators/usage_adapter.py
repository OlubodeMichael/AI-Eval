"""Attach provider-reported judge usage to an evaluation result.

Call this only when the judge response actually exposes usage. One metric
may call a model more than once; this helper stores the payload it is
given and does not guess the metric's full usage.
"""

from ai_eval.evaluators.models import EvaluationResult
from ai_eval.telemetry.models import JudgeTelemetry
from ai_eval.telemetry.usage import usage_from_payload


def with_judge_usage(
    result: EvaluationResult,
    payload: object,
    model_name: str | None = None,
    provider: str | None = None,
) -> EvaluationResult:
    """Return a copy of a result with usage read from a provider payload."""

    telemetry = result.judge_telemetry or JudgeTelemetry()
    updates = _telemetry_updates(payload, model_name, provider)
    return result.model_copy(
        update={"judge_telemetry": telemetry.model_copy(update=updates)},
    )


def _telemetry_updates(
    payload: object,
    model_name: str | None,
    provider: str | None,
) -> dict[str, object]:
    """Build telemetry updates without inventing missing usage."""

    updates: dict[str, object] = {"usage": usage_from_payload(payload)}
    if model_name is not None:
        updates["model_name"] = model_name
    if provider is not None:
        updates["provider"] = provider
    return updates
