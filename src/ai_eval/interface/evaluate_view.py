"""Evaluate tab for manual input, datasets, and analytics."""

from collections.abc import Sequence

import streamlit as st

from ai_eval.datasets.models import EvaluationCase
from ai_eval.interface.analytics_view import render_analytics
from ai_eval.interface.inputs import render_cases
from ai_eval.interface.metrics import METRICS, MetricChoice
from ai_eval.interface.reports import RUN_KEY, latest_run
from ai_eval.interface.results import RESULTS_KEY
from ai_eval.reporting.models import EvaluationRun
from ai_eval.runner.engine import run_evaluations

METRIC_CATEGORIES = ("Deterministic", "LLM", "Jev")
DEFAULT_APP_VERSION = "v1.0.0"


def render_evaluate_tab() -> None:
    """Collect cases, run the selected metrics, and chart the result."""

    cases, dataset_name = render_cases()
    selected = render_metric_choices(cases)
    render_run_action(cases, selected, dataset_name)
    run = latest_run()
    if run is None:
        st.info("Run an evaluation to see analytics.")
        return
    render_analytics(run)


def render_metric_choices(
    cases: Sequence[EvaluationCase],
) -> list[MetricChoice]:
    """Offer metrics that the current cases can support."""

    st.header("Evaluation metrics")
    if not cases:
        st.info("Add evaluation data before choosing metrics.")
        return []
    selected: list[MetricChoice] = []
    for category in METRIC_CATEGORIES:
        selected.extend(_render_category(cases, category))
    _render_unavailable(cases)
    if not selected:
        st.info("Select at least one available metric.")
    return selected


def render_run_action(
    cases: Sequence[EvaluationCase],
    selected: Sequence[MetricChoice],
    dataset_name: str,
) -> None:
    """Run the selected metrics and keep the snapshot for this session."""

    st.header("Run evaluation")
    evaluators = [metric.evaluator for metric in selected]
    can_run = bool(cases) and bool(evaluators)
    if not st.button(
        "Run evaluations",
        type="primary",
        disabled=not can_run,
    ):
        return
    with st.spinner("Running evaluations..."):
        records = run_evaluations(list(cases), evaluators)
    st.session_state[RESULTS_KEY] = records
    st.session_state[RUN_KEY] = EvaluationRun(
        app_version=DEFAULT_APP_VERSION,
        dataset_name=dataset_name,
        records=records,
    )


def _render_category(
    cases: Sequence[EvaluationCase],
    category: str,
) -> list[MetricChoice]:
    """Render one metric group and return the checked metrics."""

    available = [
        metric
        for metric in METRICS
        if metric.category == category and metric.is_available(cases)
    ]
    if not available:
        return []
    st.caption(category)
    return [metric for metric in available if _is_checked(metric)]


def _render_unavailable(cases: Sequence[EvaluationCase]) -> None:
    """Explain metrics the current cases cannot support."""

    for metric in METRICS:
        if metric.is_available(cases):
            continue
        st.caption(
            f"{metric.label} is unavailable. {metric.requirement}"
        )


def _is_checked(metric: MetricChoice) -> bool:
    """Return whether the user selected a metric."""

    return st.checkbox(
        metric.label,
        value=metric.selected_by_default,
        key=f"metric_{metric.key}",
        help=metric.requirement,
    )
