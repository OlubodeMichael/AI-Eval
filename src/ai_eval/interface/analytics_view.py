"""KPI cards, charts, and the result table for one run."""

import streamlit as st

from ai_eval.interface.analytics_data import (
    metric_averages,
    outcome_counts,
    result_rows,
)
from ai_eval.interface.charts import metric_score_bars, outcome_donut
from ai_eval.interface.reports import render_downloads
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.summary import (
    EvaluationSummary,
    summarize_evaluations,
)

KPI_LABELS = (
    ("total_cases", "Cases"),
    ("passed", "Passed"),
    ("failed", "Failed"),
    ("skipped", "Skipped"),
    ("errors", "Errors"),
)


def render_analytics(run: EvaluationRun) -> None:
    """Show the charts and table for a completed run."""

    summary = summarize_evaluations(run.records)
    st.subheader("Analytics")
    _render_kpis(summary)
    _render_charts(run, summary)
    _render_table(run)
    render_downloads(run)


def _render_kpis(summary: EvaluationSummary) -> None:
    """Show count cards and the completed pass rate."""

    columns = st.columns(len(KPI_LABELS) + 1)
    for column, (key, label) in zip(columns, KPI_LABELS, strict=False):
        column.metric(label, summary[key])
    columns[-1].metric("Pass rate", _pass_rate_label(summary))


def _render_charts(
    run: EvaluationRun,
    summary: EvaluationSummary,
) -> None:
    """Draw the outcome donut and metric score bars when data exists."""

    donut = outcome_donut(outcome_counts(summary))
    bars = metric_score_bars(metric_averages(run.records))
    if donut is None and bars is None:
        st.info("This run has no chartable results.")
        return
    left, right = st.columns(2)
    if donut is not None:
        left.plotly_chart(donut, width="stretch")
    if bars is not None:
        right.plotly_chart(bars, width="stretch")
        right.caption(
            "Skipped and error results are excluded from score averages."
        )


def _render_table(run: EvaluationRun) -> None:
    """Show one row for every metric result."""

    rows = result_rows(run)
    if not rows:
        st.info("This run has no metric results.")
        return
    st.dataframe(rows, width="stretch", hide_index=True)


def _pass_rate_label(summary: EvaluationSummary) -> str:
    """Format the completed pass rate as a percentage."""

    rate = summary["pass_rate"]
    if rate is None:
        return "—"
    return f"{rate * 100:.1f}%"
