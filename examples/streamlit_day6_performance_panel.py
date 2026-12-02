"""Optional Performance & Cost panel for the existing Streamlit dashboard.

It reads records already produced by the runner and never overwrites the
saved run. Missing latency, tokens, or prices are shown as N/A, not zero.
Streamlit is imported only when the panel renders.
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from ai_eval.reporting.performance import (
    ModelPerformance,
    PerformanceReport,
    build_performance_report,
)
from ai_eval.reporting.performance_charts import (
    cost_per_request_chart,
    latency_by_model_chart,
    model_label,
    quality_vs_cost_chart,
    token_usage_chart,
)
from ai_eval.reporting.performance_export import (
    MISSING,
    export_performance_csv,
    export_performance_json,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.pricing import PricingRegistry

if TYPE_CHECKING:
    import plotly.graph_objects as go


def render_day6_performance_panel(
    records: Sequence[CaseEvaluation],
    pricing_as_of: date,
    pricing: PricingRegistry | None = None,
    default_application_provider: str | None = None,
) -> tuple[list[CaseEvaluation], PerformanceReport]:
    """Render KPIs, charts, the model table, warnings, and downloads."""

    import streamlit as st

    enriched, report = build_performance_report(
        records,
        pricing_as_of=pricing_as_of,
        pricing=pricing,
        default_application_provider=default_application_provider,
    )
    _kpis(st, report)
    left, right = st.columns(2)
    with left, st.container(border=True):
        _chart(st, latency_by_model_chart(report),
               "No application latency was recorded for this run.")
    with right, st.container(border=True):
        _chart(st, cost_per_request_chart(report),
               "No provider/model group is fully priced.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        _chart(st, token_usage_chart(report),
               "No provider/model group reported both input and output tokens "
               "for every request.")
    with right, st.container(border=True):
        _quality_vs_cost(st, report)
    _model_table(st, report)
    _judge_line(st, report)
    _warnings(st, report)
    _downloads(st, report)
    return enriched, report


def _kpis(st, report: PerformanceReport) -> None:
    """Metric pass rate, application latency, and known application cost."""

    quality = report.quality
    latency = report.latency.application
    cost = report.costs.application
    columns = st.columns(4)
    columns[0].metric(
        "Metric pass rate",
        _percent(quality.completed_pass_rate),
        help=(
            "Share of completed metric checks that passed. Skipped and error "
            "results are excluded. This is not an end-to-end accuracy score."
        ),
    )
    columns[1].metric("Avg app latency", _ms(latency.avg_ms))
    columns[2].metric("App P95 latency", _ms(latency.p95_ms))
    columns[3].metric(
        "Known app cost",
        _usd(cost.known_subtotal_usd),
        help=f"{cost.priced_operations} of {cost.requests} requests priced.",
    )
    st.caption(
        f"{quality.completed} of {quality.total_results} metric results "
        f"completed · latency from {latency.count} of "
        f"{report.usage.application.requests} requests · "
        f"cost from {cost.priced_operations} of {cost.requests} requests"
    )


def _quality_vs_cost(st, report: PerformanceReport) -> None:
    """Pick one metric so unrelated metric scores are never averaged."""

    metrics = report.metrics()
    if not metrics:
        st.caption("No metric results to compare.")
        return
    metric = st.selectbox(
        "Metric",
        metrics,
        key="day6_quality_metric",
        help="Each metric is compared on its own.",
    )
    _chart(st, quality_vs_cost_chart(report, metric),
           "No fully priced model has completed results for this metric.")
    st.caption(
        "Descriptive only. For a fair comparison, give each model the same "
        "inputs, references, metric thresholds, and judge configuration."
    )


def _model_table(st, report: PerformanceReport) -> None:
    """Show one row per application provider/model pair."""

    if not report.models:
        return
    st.dataframe(
        [_model_row(item) for item in report.models],
        hide_index=True,
        width="stretch",
    )


def _model_row(item: ModelPerformance) -> dict[str, str]:
    """Render one provider/model group with explicit N/A values."""

    return {
        "Provider / model": model_label(item.provider, item.model_name),
        "Requests": str(item.requests),
        "Avg latency": _ms(item.latency.avg_ms),
        "P95 latency": _ms(item.latency.p95_ms),
        "Avg input tokens": _number(item.avg_input_tokens),
        "Avg output tokens": _number(item.avg_output_tokens),
        "Priced": f"{item.cost.priced_operations} of {item.cost.requests}",
        "Known cost": _usd(item.cost.known_subtotal_usd),
        "Cost / request": _usd(item.cost_per_request_usd),
    }


def _judge_line(st, report: PerformanceReport) -> None:
    """Keep judge latency and cost visibly separate from the application."""

    judge = report.latency.judge
    cost = report.costs.judges
    st.caption(
        f"Judges · avg {_ms(judge.avg_ms)}, P95 {_ms(judge.p95_ms)} from "
        f"{judge.count} timed calls · known cost {_usd(cost.known_subtotal_usd)} "
        f"from {cost.priced_operations} of {cost.requests} instrumented calls"
    )


def _warnings(st, report: PerformanceReport) -> None:
    """List every coverage gap in one collapsible block."""

    if not report.coverage_warnings:
        return
    with st.expander(f"Coverage notes ({len(report.coverage_warnings)})"):
        for warning in report.coverage_warnings:
            st.caption(f"• {warning}")


def _downloads(st, report: PerformanceReport) -> None:
    """Aggregate-only downloads. No prompt or response text is included."""

    left, right, _spacer = st.columns([1.3, 1.3, 5])
    left.download_button(
        "Performance JSON",
        data=export_performance_json(report),
        file_name="ai_eval_performance.json",
        mime="application/json",
        key="day6_performance_json",
        icon=":material/download:",
        width="stretch",
    )
    right.download_button(
        "Performance CSV",
        data=export_performance_csv(report),
        file_name="ai_eval_performance.csv",
        mime="text/csv",
        key="day6_performance_csv",
        icon=":material/download:",
        width="stretch",
    )


def _chart(st, fig: "go.Figure | None", empty: str) -> None:
    """Render a chart, or explain why the data is unavailable."""

    if fig is None:
        st.caption(empty)
        return
    st.plotly_chart(fig, width="stretch")


def _percent(value: float | None) -> str:
    return MISSING if value is None else f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return MISSING if value is None else f"{value:.1f} ms"


def _number(value: float | None) -> str:
    return MISSING if value is None else f"{value:.1f}"


def _usd(value: Decimal | None) -> str:
    return MISSING if value is None else f"${value:.6f}"
