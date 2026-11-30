"""Report downloads for the local evaluation workspace."""

import streamlit as st

from ai_eval.interface.regression_view import render_regression
from ai_eval.reporting.downloads import build_run_downloads
from ai_eval.reporting.models import EvaluationRun

RUN_KEY = "latest_run"
SIGNATURE_KEY = "latest_signature"
RUN_DOWNLOADS = (
    (
        "run.json",
        "Download saved run",
        "ai_eval_run.json",
        "application/json",
        "download_run",
    ),
    (
        "results.csv",
        "Download results CSV",
        "ai_eval_results.csv",
        "text/csv",
        "download_csv",
    ),
    (
        "summary.json",
        "Download summary",
        "ai_eval_summary.json",
        "application/json",
        "download_summary",
    ),
)


def render_reports(signature: tuple[object, ...]) -> None:
    """Offer downloads and regression comparison for the current run."""

    current_run = _current_run(signature)
    if current_run is None:
        return
    st.divider()
    render_downloads(current_run)
    render_regression(current_run)


def render_downloads(run: EvaluationRun) -> None:
    """Show the saved run, results CSV, and summary downloads."""

    st.subheader("Download reports")
    st.caption(
        f"Application: {run.app_version} | Run ID: {run.run_id}"
    )
    files = build_run_downloads(run)
    columns = st.columns(len(RUN_DOWNLOADS))
    for column, spec in zip(columns, RUN_DOWNLOADS, strict=True):
        source_name, label, file_name, mime, widget_key = spec
        column.download_button(
            label,
            data=files[source_name],
            file_name=file_name,
            mime=mime,
            key=widget_key,
        )


def _current_run(
    signature: tuple[object, ...],
) -> EvaluationRun | None:
    """Return the run that still matches the current form."""

    if st.session_state.get(SIGNATURE_KEY) != signature:
        return None
    run = st.session_state.get(RUN_KEY)
    if isinstance(run, EvaluationRun):
        return run
    return None
