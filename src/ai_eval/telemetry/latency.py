"""Separate latency summaries for application requests and judge calls.

Percentiles use the inclusive linear rank, ``(n - 1) * percentile``. That is
deterministic for a fixed sample. A handful of observations is not a
production service-level estimate. Missing measurements stay unavailable.
"""

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from ai_eval.runner.models import CaseEvaluation

_MEDIAN = 50.0
_P95 = 95.0


class LatencySummary(BaseModel):
    """Observed latency for one kind of operation."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=0, ge=0)
    avg_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


class LatencyReport(BaseModel):
    """Application timing and judge timing, kept apart."""

    model_config = ConfigDict(extra="forbid")

    application: LatencySummary
    judge: LatencySummary


def build_latency_report(
    records: Sequence[CaseEvaluation],
) -> LatencyReport:
    """Summarize application latency and judge latency separately."""

    return LatencyReport(
        application=_summarize(_application_latencies(records)),
        judge=_summarize(_judge_latencies(records)),
    )


def _application_latencies(
    records: Sequence[CaseEvaluation],
) -> list[float]:
    """Return known application request durations."""

    values: list[float] = []
    for record in records:
        telemetry = record.application_telemetry
        if telemetry is None or telemetry.latency_ms is None:
            continue
        values.append(telemetry.latency_ms)
    return values


def _judge_latencies(records: Sequence[CaseEvaluation]) -> list[float]:
    """Return known judge-call durations."""

    values: list[float] = []
    for record in records:
        for result in record.results:
            telemetry = result.judge_telemetry
            if telemetry is None or telemetry.latency_ms is None:
                continue
            values.append(telemetry.latency_ms)
    return values


def _summarize(values: Sequence[float]) -> LatencySummary:
    """Average and interpolate percentiles, or leave them unavailable."""

    if not values:
        return LatencySummary()
    return LatencySummary(
        count=len(values),
        avg_ms=sum(values) / len(values),
        p50_ms=_percentile(values, _MEDIAN),
        p95_ms=_percentile(values, _P95),
    )


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Interpolate a percentile between ordered sample ranks."""

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percentile / 100)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight
