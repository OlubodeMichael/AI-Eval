"""Baseline comparison display for the local workspace."""

from hashlib import sha256

import streamlit as st

from ai_eval.interface.charts import regression_bars
from ai_eval.interface.reports import latest_run
from ai_eval.regression.models import RegressionChange
from ai_eval.regression.reporting import summarize_regressions
from ai_eval.reporting.downloads import (
    BaselineUploadError,
    build_regression_download,
    compare_saved_baseline,
)
from ai_eval.reporting.models import EvaluationRun

REGRESSION_KEY = "regression_comparison"
COMPARISON_LABELS = (
    ("regressions", "Regressions"),
    ("improvements", "Improved"),
    ("unchanged", "Unchanged"),
    ("inconclusive", "Inconclusive"),
)


def render_regression_tab() -> None:
    """Compare the active run with an uploaded baseline."""

    st.subheader("Regression")
    current_run = latest_run()
    if current_run is None:
        st.info("Run an evaluation before comparing a baseline.")
        return
    st.caption(f"Current run {current_run.run_id}")
    render_regression(current_run)


def render_regression(current_run: EvaluationRun) -> None:
    """Upload a saved baseline and compare it with the current run."""

    st.subheader("Regression comparison")
    uploaded = st.file_uploader(
        "Upload a saved baseline",
        type=["json"],
        help="Use a run JSON downloaded from AI Eval.",
        key="baseline_upload",
    )
    if uploaded is None:
        st.info("Upload a saved run to compare it with this evaluation.")
        return

    content = uploaded.getvalue()
    if st.button("Compare with baseline", type="primary"):
        _store_comparison(current_run, content)
    _show_comparison(current_run, content)


def _store_comparison(current_run: EvaluationRun, content: bytes) -> None:
    """Compare the uploaded baseline and keep the result for this session."""

    try:
        changes = compare_saved_baseline(content, current_run)
        report = build_regression_download(content, current_run)
    except BaselineUploadError as exc:
        st.error(str(exc))
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    st.session_state[REGRESSION_KEY] = {
        "key": _comparison_key(current_run, content),
        "changes": changes,
        "report": report,
    }


def _show_comparison(current_run: EvaluationRun, content: bytes) -> None:
    """Show a comparison only when it belongs to this run and baseline."""

    stored = st.session_state.get(REGRESSION_KEY)
    if not isinstance(stored, dict):
        return
    if stored.get("key") != _comparison_key(current_run, content):
        return
    _render_summary(stored["changes"], stored["report"])


def _render_summary(
    changes: list[RegressionChange],
    report: bytes,
) -> None:
    """Show regression counts, each change, and the report download."""

    st.subheader("Regression analysis")
    summary = summarize_regressions(changes)
    columns = st.columns(len(COMPARISON_LABELS))
    for column, (summary_key, label) in zip(
        columns,
        COMPARISON_LABELS,
        strict=True,
    ):
        column.metric(label, summary[summary_key])
    figure = regression_bars(summary)
    if figure is not None:
        st.plotly_chart(figure, width="stretch")
    for change in changes:
        _render_change(change)
    st.download_button(
        "Download regression report",
        data=report,
        file_name="ai_eval_regression_report.json",
        mime="application/json",
        key="download_regression",
    )


def _render_change(change: RegressionChange) -> None:
    """Show one metric comparison."""

    st.write(f"**{change.metric}** · {change.classification.title()}")
    st.write(
        "Baseline "
        f"{_score_label(change.baseline_score)} · Candidate "
        f"{_score_label(change.candidate_score)}"
    )
    st.caption(change.reason)


def _score_label(score: float | None) -> str:
    """Format a score, keeping a missing score distinct from zero."""

    if score is None:
        return "—"
    return str(score)


def _comparison_key(
    current_run: EvaluationRun,
    content: bytes,
) -> tuple[str, str]:
    """Identify a comparison by the current run and uploaded baseline."""

    return current_run.run_id, sha256(content).hexdigest()
