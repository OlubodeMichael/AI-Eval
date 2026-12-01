"""Provider-reported token counts for application calls and judge calls.

Counts come from usage metadata. They are never estimated from response
text. A missing count stays unknown, and a reported zero stays zero.
Application usage and judge usage are totaled separately.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import TokenUsage

_INPUT_FIELDS = ("input_tokens", "prompt_tokens")
_OUTPUT_FIELDS = ("output_tokens", "completion_tokens")
_TOTAL_FIELDS = ("total_tokens",)
_USAGE_FIELDS = ("usage", "token_usage")
UsageRole = Literal["application", "judge"]


class UsageSummary(BaseModel):
    """Known token counts for one group of operations."""

    model_config = ConfigDict(extra="forbid")

    requests: int = Field(ge=0)
    input_observations: int = Field(ge=0)
    output_observations: int = Field(ge=0)
    total_observations: int = Field(ge=0)
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ModelUsage(BaseModel):
    """Token counts for one model, split by application or judge."""

    model_config = ConfigDict(extra="forbid")

    model_name: str | None
    role: UsageRole
    usage: UsageSummary


class CaseUsage(BaseModel):
    """Token counts for one evaluation case."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    input: str
    application: UsageSummary
    judges: UsageSummary


class UsageReport(BaseModel):
    """Application usage, judge usage, and their coverage."""

    model_config = ConfigDict(extra="forbid")

    application: UsageSummary
    judges: UsageSummary
    by_model: list[ModelUsage]
    by_case: list[CaseUsage]


def usage_from_payload(payload: object) -> TokenUsage | None:
    """Read token counts from a provider payload, or return None."""

    raw = _usage_object(payload)
    if raw is None:
        return None
    usage = TokenUsage(
        input_tokens=_first_count(raw, _INPUT_FIELDS),
        output_tokens=_first_count(raw, _OUTPUT_FIELDS),
        total_tokens=_first_count(raw, _TOTAL_FIELDS),
    )
    if _has_count(usage):
        return usage
    return None


def resolved_total_tokens(usage: TokenUsage | None) -> int | None:
    """Return the provider total, or the sum of two reported components."""

    if usage is None:
        return None
    if usage.total_tokens is not None:
        return usage.total_tokens
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    return usage.input_tokens + usage.output_tokens


def build_usage_report(records: Sequence[CaseEvaluation]) -> UsageReport:
    """Summarize observed application usage and judge usage separately."""

    return UsageReport(
        application=_summarize(_application_usages(records)),
        judges=_summarize(_judge_usages(records)),
        by_model=_usage_by_model(records),
        by_case=_usage_by_case(records),
    )


def _usage_object(payload: object) -> Mapping[str, object] | None:
    """Return the first supported usage object on a JSON payload."""

    if not isinstance(payload, dict):
        return None
    for name in _USAGE_FIELDS:
        if name not in payload:
            continue
        value = payload[name]
        if isinstance(value, dict):
            return value
        return None
    return None


def _first_count(
    raw: Mapping[str, object],
    names: tuple[str, ...],
) -> int | None:
    """Return the first valid count among accepted field names."""

    for name in names:
        if name not in raw:
            continue
        count = _token_count(raw[name])
        if count is not None:
            return count
    return None


def _token_count(value: object) -> int | None:
    """Accept a non-negative integer and reject coerced lookalikes."""

    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _has_count(usage: TokenUsage) -> bool:
    """Return whether a usage record contains any accepted count."""

    return any(
        count is not None
        for count in (
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
        )
    )


def _application_usages(
    records: Sequence[CaseEvaluation],
) -> list[TokenUsage | None]:
    """Return one usage slot for every application request."""

    return [_application_usage(record) for record in records]


def _application_usage(record: CaseEvaluation) -> TokenUsage | None:
    """Return application usage when the request recorded it."""

    telemetry = record.application_telemetry
    if telemetry is None:
        return None
    return telemetry.usage


def _judge_usages(
    records: Sequence[CaseEvaluation],
) -> list[TokenUsage | None]:
    """Return one usage slot for every result that has judge telemetry."""

    return [
        result.judge_telemetry.usage
        for record in records
        for result in record.results
        if result.judge_telemetry is not None
    ]


def _usage_by_model(records: Sequence[CaseEvaluation]) -> list[ModelUsage]:
    """Group observed usage by role and model without combining roles."""

    groups: dict[tuple[UsageRole, str | None], list[TokenUsage | None]] = {}
    for record in records:
        _add_usage(
            groups,
            "application",
            _application_model(record),
            _application_usage(record),
        )
        _add_judge_usage(groups, record)
    return [
        ModelUsage(model_name=name, role=role, usage=_summarize(samples))
        for (role, name), samples in groups.items()
    ]


def _add_judge_usage(
    groups: dict[tuple[UsageRole, str | None], list[TokenUsage | None]],
    record: CaseEvaluation,
) -> None:
    """Add each judged metric on one case to its model group."""

    for result in record.results:
        telemetry = result.judge_telemetry
        if telemetry is None:
            continue
        _add_usage(groups, "judge", telemetry.model_name, telemetry.usage)


def _add_usage(
    groups: dict[tuple[UsageRole, str | None], list[TokenUsage | None]],
    role: UsageRole,
    model_name: str | None,
    usage: TokenUsage | None,
) -> None:
    """Append one operation to a role and model group."""

    groups.setdefault((role, model_name), []).append(usage)


def _application_model(record: CaseEvaluation) -> str | None:
    """Return the application model name when telemetry recorded one."""

    telemetry = record.application_telemetry
    if telemetry is None:
        return None
    return telemetry.model_name


def _usage_by_case(records: Sequence[CaseEvaluation]) -> list[CaseUsage]:
    """Summarize each case without mixing its two usage sources."""

    return [
        CaseUsage(
            index=index,
            input=record.case.input,
            application=_summarize([_application_usage(record)]),
            judges=_summarize(_judge_usages([record])),
        )
        for index, record in enumerate(records)
    ]


def _summarize(usages: Sequence[TokenUsage | None]) -> UsageSummary:
    """Sum observed counts and record how many operations supplied them."""

    inputs = _counts(usages, "input_tokens")
    outputs = _counts(usages, "output_tokens")
    totals = [
        total
        for usage in usages
        if (total := resolved_total_tokens(usage)) is not None
    ]
    return UsageSummary(
        requests=len(usages),
        input_observations=len(inputs),
        output_observations=len(outputs),
        total_observations=len(totals),
        input_tokens=_sum_or_none(inputs),
        output_tokens=_sum_or_none(outputs),
        total_tokens=_sum_or_none(totals),
    )


def _counts(
    usages: Sequence[TokenUsage | None],
    field_name: str,
) -> list[int]:
    """Collect one reported component, skipping unknown values."""

    counts: list[int] = []
    for usage in usages:
        if usage is None:
            continue
        value = getattr(usage, field_name)
        if isinstance(value, int):
            counts.append(value)
    return counts


def _sum_or_none(values: Sequence[int]) -> int | None:
    """Return a known subtotal, or None when nothing was observed."""

    if not values:
        return None
    return sum(values)
