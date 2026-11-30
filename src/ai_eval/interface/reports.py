"""Report downloads for the local evaluation workspace."""

import streamlit as st

from ai_eval.reporting.downloads import build_run_downloads
from ai_eval.reporting.models import EvaluationRun

RUN_KEY = "latest_run"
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


def latest_run() -> EvaluationRun | None:
    """Return the evaluation snapshot stored in this browser session."""

    run = st.session_state.get(RUN_KEY)
    if isinstance(run, EvaluationRun):
        return run
    return None


def render_downloads(run: EvaluationRun) -> None:
    """Show the saved run, results CSV, and summary downloads."""

    st.subheader("Download reports")
    st.caption(f"Run ID: {run.run_id}")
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
