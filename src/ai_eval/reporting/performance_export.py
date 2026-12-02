"""Aggregate JSON and CSV exports for a performance report.

Exports contain counts, rates, latency, tokens, and costs only. They never
include prompt, response, expected-output, or context text. Missing values
are written as ``N/A``, never as zero.
"""

import csv
from decimal import Decimal
from io import StringIO

from ai_eval.reporting.performance import (
    MetricQuality,
    ModelPerformance,
    PerformanceReport,
)
from ai_eval.telemetry.cost import CostCoverage
from ai_eval.telemetry.latency import LatencySummary
from ai_eval.telemetry.usage import UsageSummary

MISSING = "N/A"
CSV_COLUMNS = (
    "section",
    "role",
    "provider",
    "model",
    "metric",
    "requests",
    "results",
    "completed",
    "passed",
    "failed",
    "skipped",
    "errors",
    "pass_rate",
    "average_score",
    "latency_observations",
    "avg_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "avg_input_tokens",
    "avg_output_tokens",
    "priced_operations",
    "known_cost_usd",
    "complete_cost_usd",
    "cost_per_request_usd",
)


def export_performance_json(report: PerformanceReport) -> str:
    """Serialize the aggregate report. Decimal costs stay exact strings."""

    return report.model_dump_json(indent=2)


def export_performance_csv(report: PerformanceReport) -> str:
    """Write summary, per-model, and per-metric rows to one CSV."""

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    rows = [
        _summary_row(
            "application",
            report.latency.application,
            report.usage.application,
            report.costs.application,
            _complete(report.costs.application),
        ),
        _summary_row(
            "judge",
            report.latency.judge,
            report.usage.judges,
            report.costs.judges,
            _complete(report.costs.judges),
        ),
        *(_model_row(item) for item in report.models),
        *(_metric_row(item) for item in report.quality_by_metric),
    ]
    for row in rows:
        writer.writerow({column: _cell(row.get(column)) for column in CSV_COLUMNS})
    return buffer.getvalue()


def _summary_row(
    role: str,
    latency: LatencySummary,
    usage: UsageSummary,
    cost: CostCoverage,
    complete: Decimal | None,
) -> dict[str, object]:
    """One totals row for application requests or judge calls."""

    return {
        "section": "summary",
        "role": role,
        "requests": usage.requests,
        **_latency_cells(latency),
        **_usage_cells(usage),
        "priced_operations": cost.priced_operations,
        "known_cost_usd": cost.known_subtotal_usd,
        "complete_cost_usd": complete,
    }


def _model_row(item: ModelPerformance) -> dict[str, object]:
    """One application provider/model group."""

    return {
        "section": "model",
        "role": "application",
        "provider": item.provider,
        "model": item.model_name,
        "requests": item.requests,
        **_latency_cells(item.latency),
        **_usage_cells(item.usage),
        "avg_input_tokens": item.avg_input_tokens,
        "avg_output_tokens": item.avg_output_tokens,
        "priced_operations": item.cost.priced_operations,
        "known_cost_usd": item.cost.known_subtotal_usd,
        "complete_cost_usd": _complete(item.cost),
        "cost_per_request_usd": item.cost_per_request_usd,
    }


def _metric_row(item: MetricQuality) -> dict[str, object]:
    """One metric outcome for one provider/model group."""

    return {
        "section": "metric_quality",
        "role": "application",
        "provider": item.provider,
        "model": item.model_name,
        "metric": item.metric,
        "results": item.results,
        "completed": item.completed,
        "passed": item.passed,
        "failed": item.failed,
        "skipped": item.skipped,
        "errors": item.errors,
        "pass_rate": item.pass_rate,
        "average_score": item.average_score,
    }


def _latency_cells(latency: LatencySummary) -> dict[str, object]:
    """Latency columns, unavailable when nothing was measured."""

    return {
        "latency_observations": latency.count,
        "avg_latency_ms": latency.avg_ms,
        "p50_latency_ms": latency.p50_ms,
        "p95_latency_ms": latency.p95_ms,
    }


def _usage_cells(usage: UsageSummary) -> dict[str, object]:
    """Known token totals."""

    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
    }


def _complete(cost: CostCoverage) -> Decimal | None:
    """Return the subtotal only when every operation was priced."""

    if cost.requests == 0 or cost.priced_operations != cost.requests:
        return None
    return cost.known_subtotal_usd


def _cell(value: object) -> str:
    """Render a CSV cell, keeping a missing value distinct from zero."""

    if value is None:
        return MISSING
    if isinstance(value, float):
        return str(round(value, 4))
    return str(value)
