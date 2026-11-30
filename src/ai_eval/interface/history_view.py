"""History tab for comparable uploaded evaluation runs."""

from collections.abc import Sequence
from typing import Protocol

import streamlit as st

from ai_eval.interface.charts import history_line
from ai_eval.interface.history import HistoryPoint, history_series
from ai_eval.interface.reports import latest_run
from ai_eval.reporting.downloads import (
    BaselineUploadError,
    load_uploaded_baseline,
)
from ai_eval.reporting.models import EvaluationRun

HISTORY_KEY = "history_runs"


class SavedRunUpload(Protocol):
    """The uploaded-file attributes this tab reads."""

    name: str

    def getvalue(self) -> bytes:
        """Return the uploaded file bytes."""
        ...


def render_history_tab() -> None:
    """Upload saved runs and chart comparable pass rates."""

    st.subheader("History")
    st.caption("Uploaded runs stay in this browser session only.")
    uploads = st.file_uploader(
        "Upload saved run JSON files",
        type=["json"],
        accept_multiple_files=True,
        key="history_uploads",
    )
    _remember_uploads(uploads or [])
    runs = _runs_for_chart()
    if len(runs) < 2:
        st.info(
            "Upload at least two comparable saved runs from different "
            "application versions. The active run is included automatically."
        )
        return
    active = latest_run()
    points, notes = history_series(
        runs,
        None if active is None else active.run_id,
    )
    _render_chart(points)
    for note in notes:
        st.caption(note)


def _remember_uploads(uploads: Sequence[SavedRunUpload]) -> None:
    """Store newly uploaded runs by their run ID."""

    stored = list(st.session_state.get(HISTORY_KEY, []))
    known = {run.run_id for run in stored}
    for uploaded in uploads:
        run = _read_upload(uploaded)
        if run is None or run.run_id in known:
            continue
        stored.append(run)
        known.add(run.run_id)
    st.session_state[HISTORY_KEY] = stored


def _read_upload(uploaded: SavedRunUpload) -> EvaluationRun | None:
    """Validate one uploaded evaluation run."""

    try:
        return load_uploaded_baseline(uploaded.getvalue())
    except BaselineUploadError as exc:
        st.error(f"{uploaded.name}: {exc}")
        return None


def _runs_for_chart() -> list[EvaluationRun]:
    """Combine uploaded runs with the active run."""

    runs = list(st.session_state.get(HISTORY_KEY, []))
    active = latest_run()
    if active is None:
        return runs
    if any(run.run_id == active.run_id for run in runs):
        return runs
    return [*runs, active]


def _render_chart(points: Sequence[HistoryPoint]) -> None:
    """Draw the history line when two versions have completed rates."""

    figure = history_line(
        [(point.label, point.pass_rate_percent) for point in points]
    )
    if figure is None:
        st.info("Two completed comparable versions are needed for the line.")
        return
    st.plotly_chart(figure, width="stretch")
