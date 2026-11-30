"""Result display for the local evaluation workspace."""

from collections.abc import Sequence

import streamlit as st

from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.runner.models import CaseEvaluation

RESULTS_KEY = "latest_records"
STATUS_LABELS = (
    (EvaluationStatus.PASSED, "Passed"),
    (EvaluationStatus.FAILED, "Failed"),
    (EvaluationStatus.SKIPPED, "Skipped"),
    (EvaluationStatus.ERROR, "Errors"),
)


def render_results() -> None:
    """Show the most recent evaluation records."""

    records = st.session_state.get(RESULTS_KEY)
    st.header("Evaluation results")
    if not records:
        st.info("Run an evaluation to see results.")
        return

    render_result_counts(records)
    for case_index, record in enumerate(records, start=1):
        render_case_results(case_index, record)


def render_result_counts(records: Sequence[CaseEvaluation]) -> None:
    """Show how many checks passed, failed, were skipped, or errored."""

    counts = {status: 0 for status in EvaluationStatus}
    for record in records:
        for result in record.results:
            counts[result.status] += 1

    columns = st.columns(len(STATUS_LABELS))
    for column, (status, label) in zip(columns, STATUS_LABELS, strict=True):
        column.metric(label, counts[status])


def render_case_results(case_index: int, record: CaseEvaluation) -> None:
    """Show every metric result for one case."""

    st.subheader(f"Case {case_index}")
    st.write(record.case.input)
    for result in record.results:
        score = "—" if result.score is None else str(result.score)
        st.write(f"**{result.metric}** · {result.status.value} · {score}")
        st.caption(result.reason)
