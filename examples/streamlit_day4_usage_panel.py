"""Optional token-usage panel for an existing Streamlit dashboard.

This reads records already produced by the evaluation runner. It does not
replace the dashboard or send the run to another service.
"""

from collections.abc import Sequence

import streamlit as st

from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.usage import (
    UsageReport,
    UsageSummary,
    build_usage_report,
)


def render_day4_usage_panel(records: Sequence[CaseEvaluation]) -> None:
    """Show application and judge token coverage for one run."""

    report = build_usage_report(records)
    st.subheader("Token usage")
    if report.application.requests == 0:
        st.caption("No application requests to summarize.")
    _comparison(report)
    _model_breakdown(report)
    _case_breakdown(report)
    st.download_button(
        "Usage JSON",
        data=report.model_dump_json(indent=2),
        file_name="ai_eval_usage.json",
        mime="application/json",
        key="day4_usage_download",
    )


def _comparison(report: UsageReport) -> None:
    """Show application usage beside judge usage."""

    application, judges = st.columns(2)
    with application:
        st.markdown("**Application**")
        _coverage(report.application)
    with judges:
        st.markdown("**Judges**")
        _coverage(report.judges)


def _coverage(summary: UsageSummary) -> None:
    """Show known totals and how many operations reported them."""

    st.caption(
        "Known total "
        f"{_tokens(summary.total_tokens)} from "
        f"{summary.total_observations} of {summary.requests} requests"
    )
    st.caption(
        "Input tokens "
        f"{_tokens(summary.input_tokens)} from "
        f"{summary.input_observations} requests"
    )
    st.caption(
        "Output tokens "
        f"{_tokens(summary.output_tokens)} from "
        f"{summary.output_observations} requests"
    )


def _model_breakdown(report: UsageReport) -> None:
    """Show usage grouped by model and role."""

    rows = [
        _model_row(item.role, item.model_name, item.usage)
        for item in report.by_model
    ]
    if not rows:
        st.caption("No model breakdown is available.")
        return
    st.dataframe(rows, hide_index=True, width="stretch")


def _model_row(
    role: str,
    model_name: str | None,
    usage: UsageSummary,
) -> dict[str, str]:
    """Render one model group without combining application and judge rows."""

    return {
        "Role": role,
        "Model": model_name if model_name else "unavailable",
        "Requests": str(usage.requests),
        "Observed totals": str(usage.total_observations),
        "Total tokens": _tokens(usage.total_tokens),
    }


def _case_breakdown(report: UsageReport) -> None:
    """Show per-case coverage without adding the two sources together."""

    if not report.by_case:
        return
    st.dataframe(
        [
            _case_row(item.index, item.application, item.judges)
            for item in report.by_case
        ],
        hide_index=True,
        width="stretch",
    )


def _case_row(
    index: int,
    application: UsageSummary,
    judges: UsageSummary,
) -> dict[str, str]:
    """Render one case as separate application and judge totals."""

    return {
        "Case": str(index),
        "Application tokens": _tokens(application.total_tokens),
        "Application coverage": (
            f"{application.total_observations} of {application.requests}"
        ),
        "Judge tokens": _tokens(judges.total_tokens),
        "Judge coverage": f"{judges.total_observations} of {judges.requests}",
    }


def _tokens(value: int | None) -> str:
    """Render a known count, or say that it is unavailable."""

    if value is None:
        return "unavailable"
    return str(value)
