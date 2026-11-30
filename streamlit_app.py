"""Local Streamlit interface for running AI Eval."""

from collections.abc import Sequence

import streamlit as st
from dotenv import load_dotenv

from ai_eval.datasets.models import EvaluationCase
from ai_eval.interface.inputs import render_cases
from ai_eval.interface.metrics import METRICS, MetricChoice
from ai_eval.interface.reports import (
    RUN_KEY,
    SIGNATURE_KEY,
    render_reports,
)
from ai_eval.interface.results import RESULTS_KEY, render_results
from ai_eval.reporting.models import EvaluationRun
from ai_eval.runner.engine import run_evaluations

load_dotenv()

PAGE_TITLE = "AI Eval"
APP_VERSION = "v0.1"


def main() -> None:
    """Render the local evaluation workspace."""

    st.set_page_config(page_title=PAGE_TITLE, layout="centered")
    st.title(PAGE_TITLE)
    st.caption(f"Local evaluation workspace · {APP_VERSION}")

    cases, dataset_name = render_cases()
    selected = render_metric_choices(cases)
    app_version = render_app_version()
    signature = evaluation_signature(
        cases,
        selected,
        app_version,
        dataset_name,
    )
    render_run_action(
        cases,
        selected,
        app_version,
        dataset_name,
        signature,
    )
    render_results()
    render_reports(signature)


def render_metric_choices(
    cases: Sequence[EvaluationCase],
) -> list[MetricChoice]:
    """Offer only the metrics that the current cases can support."""

    st.header("Evaluation metrics")
    if not cases:
        st.info("Add evaluation data before choosing metrics.")
        return []

    selected: list[MetricChoice] = []
    for metric in METRICS:
        if not metric.is_available(cases):
            st.caption(
                f"{metric.label} is unavailable. {metric.requirement}"
            )
            continue
        checked = st.checkbox(
            metric.label,
            value=metric.selected_by_default,
            key=f"metric_{metric.key}",
            help=metric.requirement,
        )
        if checked:
            selected.append(metric)
    if not selected:
        st.info("Select at least one available metric.")
    return selected


def render_app_version() -> str:
    """Collect the version of the AI application being evaluated."""

    st.header("Run evaluation")
    return st.text_input(
        "Application version",
        value="v1.0.0",
        help="Identify the version of the AI app being evaluated.",
    )


def evaluation_signature(
    cases: Sequence[EvaluationCase],
    selected: Sequence[MetricChoice],
    app_version: str,
    dataset_name: str,
) -> tuple[object, ...]:
    """Identify the inputs that produced the latest evaluation."""

    return (
        tuple(case.model_dump_json() for case in cases),
        tuple(metric.key for metric in selected),
        app_version.strip(),
        dataset_name,
    )


def render_run_action(
    cases: Sequence[EvaluationCase],
    selected: Sequence[MetricChoice],
    app_version: str,
    dataset_name: str,
    signature: tuple[object, ...],
) -> None:
    """Run the selected metrics and keep the snapshot for this session."""

    evaluators = [metric.evaluator for metric in selected]
    can_run = bool(cases) and bool(evaluators) and bool(app_version.strip())
    if not st.button(
        "Run evaluations",
        type="primary",
        disabled=not can_run,
    ):
        return

    with st.spinner("Running evaluations..."):
        records = run_evaluations(list(cases), evaluators)
    run = EvaluationRun(
        app_version=app_version.strip(),
        dataset_name=dataset_name,
        records=records,
    )
    st.session_state[RESULTS_KEY] = records
    st.session_state[RUN_KEY] = run
    st.session_state[SIGNATURE_KEY] = signature


main()
