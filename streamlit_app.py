"""AI Eval v0.1: local-first Streamlit evaluation and analytics UI.

Place this file at your repository root. It expects the ai_eval package
created in Days 1-6 and the reporting/downloads helpers from Day 7 Task 2.
Run with: PYTHONPATH=src uv run streamlit run streamlit_app.py
"""

import csv
import json
import os
from collections import Counter, defaultdict
from datetime import date
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from ai_eval.benchmarking.comparison import (
    find_disagreements,
    summarize_benchmark,
)
from ai_eval.benchmarking.judges import (
    JudgeMetricName,
    JudgeMode,
    evaluate_with_judge,
)
from ai_eval.benchmarking.loader import BenchmarkLoadError, load_benchmark
from ai_eval.benchmarking.models import BenchmarkExample
from ai_eval.benchmarking.runner import BenchmarkPrediction, run_benchmark
from ai_eval.datasets.loader import DatasetLoadError, parse_dataset
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
    evaluate_faithfulness,
)
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.interface.history import history_series
from ai_eval.regression.models import RegressionChange
from ai_eval.regression.reporting import summarize_regressions
from ai_eval.reporting.downloads import (
    BaselineUploadError,
    build_regression_download,
    build_run_downloads,
    compare_saved_baseline,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.telemetry.cost import attach_cost_estimates
from ai_eval.telemetry.pricing import PricingRegistry
from ai_eval.reporting.summary import summarize_evaluations
from ai_eval.runner.engine import Evaluator, run_evaluations
from ai_eval.runner.models import CaseEvaluation
from examples.streamlit_day3_panel import render_day3_panel
from examples.streamlit_day4_usage_panel import render_day4_usage_panel
from examples.streamlit_day5_cost_panel import render_day5_cost_panel
from examples.streamlit_http_panel import (
    HTTP_CAPTURED_KEY,
    apply_stored_telemetry,
    render_http_panel,
)

MAX_UPLOAD_BYTES = 10_000_000
MAX_CASES = 25
DEFAULT_APP_VERSION = "v1.0.0"
BAR_COLOR = "#7C9CFF"
STATUS_COLORS = {
    "passed": "#19A783",
    "failed": "#E36B69",
    "skipped": "#9CA3AF",
    "error": "#E5AC4F",
}
REGRESSION_COLORS = {
    "regression": "#E36B69",
    "improvement": "#19A783",
    "unchanged": "#9CA3AF",
    "inconclusive": "#E5AC4F",
}
MODE_NAMES = {"llm": "LLM", "hybrid": "Hybrid", "system_one": "Jev"}
COMPLETED = {EvaluationStatus.PASSED, EvaluationStatus.FAILED}
RUN_KEY = "latest_run"
RUN_SIGNATURE_KEY = "run_signature"
REGRESSION_KEY = "regression_comparison"
BENCHMARK_KEY = "benchmark_predictions"
HISTORY_KEY = "history_runs"
DEFAULT_WORKERS = 2
SAMPLE_PRICING_DATE = date(2026, 12, 1)
SAMPLE_APPLICATION_PROVIDER = "demo-provider"
MAX_UI_WORKERS = 4
OUTCOME_LABELS = (
    ("Passed", "passed"),
    ("Failed", "failed"),
    ("Skipped", "skipped"),
    ("Error", "error"),
)
REGRESSION_LABELS = (
    ("Regressions", "regressions", "regression"),
    ("Improved", "improvements", "improvement"),
    ("Unchanged", "unchanged", "unchanged"),
    ("Inconclusive", "inconclusive", "inconclusive"),
)
Availability = Callable[[Sequence[EvaluationCase]], bool]
CHART_HEIGHT = 280
GRID_COLOR = "rgba(139,148,158,0.15)"

STYLES = """
<style>
:root {
  --ae-surface: #161B22;
  --ae-border: #262C36;
  --ae-muted: #8B949E;
}
[data-testid="stHeader"] { background: transparent; height: 2.25rem; }
[data-testid="stDecoration"] { display: none; }
.block-container { padding: 1.75rem 2.5rem 2.5rem; max-width: 1440px; }
[data-testid="stVerticalBlock"] { gap: 0.9rem; }
[data-testid="stHorizontalBlock"] { gap: 1rem; }
[data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
[data-testid="stCaptionContainer"] { line-height: 1.4; }

/* Header bar */
.ae-bar { display: flex; align-items: baseline; gap: .75rem; margin: 0 0 .75rem; }
.ae-title { font-size: 1.35rem; font-weight: 700; letter-spacing: -.01em; line-height: 1.2; }
.ae-bar span { color: var(--ae-muted); font-size: .8rem; }

/* Section labels replace large headers */
.ae-label {
  font-size: .7rem; font-weight: 600; letter-spacing: .07em;
  text-transform: uppercase; color: var(--ae-muted); margin: .5rem 0 .1rem;
}
.ae-empty {
  border: 1px dashed var(--ae-border); border-radius: 8px;
  padding: 1.25rem 1.5rem; color: var(--ae-muted); font-size: .88rem;
}
.ae-progress {
  border: 1px solid var(--ae-border); border-radius: 12px;
  padding: 1rem 1.1rem 1.1rem; background: rgba(255,255,255,0.015);
}
.ae-progress-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: .8rem; }
.ae-progress-title { font-size: 1.02rem; font-weight: 600; }
.ae-badge {
  font-size: .72rem; font-weight: 600; padding: .2rem .6rem; border-radius: 999px;
  background: rgba(62,138,126,.18); color: #6FC7B8;
}
.ae-progress-row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: .55rem; }
.ae-progress-row span:first-child { color: var(--ae-muted); font-size: .88rem; }
.ae-progress-row span:last-child { font-size: 1.05rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.ae-track { height: 10px; border-radius: 999px; background: #1F242C; overflow: hidden; }
.ae-fill { height: 100%; border-radius: 999px; background: #3E8A7E; transition: width .25s ease-out; }
@media (prefers-reduced-motion: reduce) { .ae-fill { transition: none; } }
.ae-meta { color: var(--ae-muted); font-size: .78rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.75rem; border-bottom: 1px solid var(--ae-border); }
.stTabs [data-baseweb="tab"] { height: 2.6rem; padding: 0; font-size: .88rem; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

/* KPI cards */
[data-testid="stMetric"] {
  background: var(--ae-surface); border: 1px solid var(--ae-border);
  border-radius: 10px; padding: .85rem 1rem;
}
[data-testid="stMetricLabel"] p {
  font-size: .7rem; text-transform: uppercase; letter-spacing: .06em; color: var(--ae-muted);
}
[data-testid="stMetricValue"] {
  font-size: 1.3rem; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.3;
}

/* Bordered panels */
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--ae-border) !important; border-radius: 12px; }
[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] { padding: .5rem .35rem; }

/* Inputs, uploads, alerts */
[data-testid="stWidgetLabel"] { min-height: 1.25rem; margin-bottom: .3rem; }
[data-testid="stWidgetLabel"] p { font-size: .8rem; }
[data-testid="stFileUploaderDropzone"] { padding: .9rem 1rem; }
[data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
[data-testid="stAlertContainer"] { padding: .7rem 1rem; }
[data-testid="stAlertContainer"] p { font-size: .82rem; }
.stButton button, .stDownloadButton button { min-height: 2.5rem; padding: .35rem 1rem; }
[data-testid="stPlotlyChart"] { margin: 0; }
</style>
"""


# ------------------------------ Layout helpers -------------------------------

def label(text: str) -> None:
    """Render a small uppercase section label."""

    st.markdown(f'<div class="ae-label">{text}</div>', unsafe_allow_html=True)


def empty_state(text: str) -> None:
    """Render a quiet placeholder instead of a large alert block."""

    st.markdown(f'<div class="ae-empty">{text}</div>', unsafe_allow_html=True)


def meta(text: str) -> None:
    """Render monospace metadata such as run IDs."""

    st.markdown(f'<div class="ae-meta">{text}</div>', unsafe_allow_html=True)


# -------------------------- Visualization helpers ----------------------------

def style_figure(fig: go.Figure, height: int = CHART_HEIGHT) -> go.Figure:
    """Apply the shared compact, transparent chart frame."""

    fig.update_layout(
        height=height,
        margin={"l": 12, "r": 12, "t": 40, "b": 12},
        font={"size": 11},
        title={"x": 0, "xanchor": "left", "font": {"size": 13}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": -0.05, "x": 0},
        bargap=0.45,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, title_font={"size": 11})
    return fig


def outcomes_chart(
    records: Sequence[CaseEvaluation],
) -> go.Figure | None:
    """Draw a donut for outcome counts that actually occurred."""

    counts = Counter(
        result.status.value
        for record in records
        for result in record.results
    )
    pairs = [
        (label, key)
        for label, key in OUTCOME_LABELS
        if counts[key]
    ]
    if not pairs:
        return None

    fig = go.Figure(go.Pie(
        labels=[label for label, _key in pairs],
        values=[counts[key] for _label, key in pairs],
        hole=0.65,
        marker={"colors": [STATUS_COLORS[key] for _label, key in pairs]},
        textinfo="percent",
        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        sort=False,
    ))
    total = sum(counts[key] for _label, key in pairs)
    fig.update_layout(
        title="Outcomes",
        annotations=[{
            "text": f"<b>{total}</b><br>results",
            "showarrow": False,
            "font": {"size": 14},
        }],
    )
    return style_figure(fig)


def scores_chart(
    records: Sequence[CaseEvaluation],
) -> go.Figure | None:
    """Draw average scores, leaving out skipped and error results."""

    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for result in record.results:
            if result.status not in COMPLETED or result.score is None:
                continue
            grouped[result.metric].append(result.score)
    if not grouped:
        return None
    labels = sorted(grouped)
    fig = go.Figure(go.Bar(
        x=labels,
        y=[round(sum(grouped[label]) / len(grouped[label]), 4) for label in labels],
        marker_color=BAR_COLOR,
        width=0.35 if len(labels) < 3 else None,
        text=[f"{sum(grouped[k]) / len(grouped[k]):.2f}" for k in labels],
        textposition="outside",
    ))
    fig.update_yaxes(range=[0, 1.1], title="Average score")
    fig.update_layout(title="Metric performance")
    return style_figure(fig)


def regression_chart(summary: dict[str, int]) -> go.Figure | None:
    """Draw the regression distribution when a comparison has results."""

    values = [summary[key] for _label, key, _color in REGRESSION_LABELS]
    if not sum(values):
        return None
    fig = go.Figure(go.Bar(
        x=[label for label, _key, _color in REGRESSION_LABELS],
        y=values,
        marker_color=[
            REGRESSION_COLORS[color]
            for _label, _key, color in REGRESSION_LABELS
        ],
    ))
    fig.update_layout(title="Regression distribution")
    return style_figure(fig)


def agreement_chart(
    summaries: dict[str, dict[str, object]],
) -> go.Figure | None:
    """Draw agreement for judge modes that finished at least one case."""

    labels: list[str] = []
    values: list[float] = []
    for mode, summary in summaries.items():
        rate = summary["agreement_rate"]
        if not isinstance(rate, int | float):
            continue
        labels.append(MODE_NAMES.get(mode, mode))
        values.append(float(rate))
    if not labels:
        return None
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=BAR_COLOR))
    fig.update_yaxes(range=[0, 100], title="Agreement %")
    fig.update_layout(title="Judge agreement")
    return style_figure(fig)


def history_chart(points: Sequence[tuple[str, float]]) -> go.Figure | None:
    """Draw completed pass rates when at least two versions exist."""

    if len(points) < 2:
        return None
    fig = go.Figure(go.Scatter(
        x=[label for label, _rate in points],
        y=[rate for _label, rate in points],
        mode="lines+markers",
        line={"color": BAR_COLOR, "width": 3},
        marker={"size": 10},
    ))
    fig.update_yaxes(range=[0, 100], title="Completed pass rate %")
    fig.update_layout(title="Pass rate by version")
    return style_figure(fig)


def show_chart(fig: go.Figure | None) -> None:
    """Render a chart only when it was built from real results."""

    if fig is not None:
        st.plotly_chart(fig, width="stretch")


# ------------------------------- Evaluate tab --------------------------------

def metric_choices() -> tuple[tuple[str, str, Evaluator, Availability, bool], ...]:
    """Return the selectable metrics and the evidence each one needs."""

    return (
        ("Exact match", "Deterministic", evaluate_exact_match, _has_expected, True),
        ("Answer relevancy", "LLM", evaluate_answer_relevancy, _has_cases, False),
        ("Faithfulness", "LLM", evaluate_faithfulness, _has_cases, False),
        ("Answer relevancy · Jev", "Jev", _jev("answer_relevancy"), _has_cases, False),
        ("Faithfulness · Jev", "Jev", _jev("faithfulness"), _has_cases, False),
    )


def _jev(metric_name: JudgeMetricName) -> Evaluator:
    """Return a Jev-only judge for one metric."""

    return partial(evaluate_with_judge, metric_name=metric_name, mode="system_one")


def render_evaluate() -> None:
    """Configuration panel on the left, analytics on the right."""

    setup, results = st.columns([5, 8], gap="large")
    # Results render first: a running job blocks inside the setup column.
    with results:
        render_results()
    with setup, st.container(border=True):
        label("Data")
        method = st.segmented_control(
            "Input method",
            ["Manual entry", "Upload dataset", "HTTP API", "Concurrent"],
            default="Manual entry",
            label_visibility="collapsed",
            key="input_method",
        )
        if method == "Concurrent":
            _render_concurrent_evaluation()
            return
        cases, dataset_name = render_cases(method)
        selected = render_metric_picker(cases)
        run_evaluation(cases, selected, dataset_name)


def render_results() -> None:
    """Show the latest run, or a placeholder while a job is active."""

    if not _run_matches_settings():
        empty_state(
            "Concurrency changed. Run the evaluation again to refresh results."
        )
        return
    run = latest_run()
    if run is None:
        empty_state(
            "No results yet. Add data, pick metrics, and run an "
            "evaluation to see KPIs, charts, and the result table."
        )
        return
    render_analytics(run)


def render_cases(method: str | None) -> tuple[list[EvaluationCase], str]:
    """Collect one manual case, a dataset, or sequential HTTP outputs."""

    if method == "Upload dataset":
        st.session_state[HTTP_CAPTURED_KEY] = []
        return uploaded_cases()
    if method == "HTTP API":
        captured = render_http_panel()
        st.session_state[HTTP_CAPTURED_KEY] = captured
        return [item.case for item in captured], "http-api"
    st.session_state[HTTP_CAPTURED_KEY] = []
    return manual_case(), "manual-entry"


def _render_concurrent_evaluation() -> None:
    """Run the Day 3 panel and save its records with the existing run."""

    finished = render_day3_panel(
        {
            "exact_match": evaluate_exact_match,
            "answer_relevancy": evaluate_answer_relevancy,
            "faithfulness": evaluate_faithfulness,
        },
        judge_metrics=frozenset({"answer_relevancy", "faithfulness"}),
    )
    if not finished:
        return
    st.session_state[RUN_KEY] = EvaluationRun(
        app_version=DEFAULT_APP_VERSION,
        dataset_name="concurrent-http",
        records=finished,
    )
    st.session_state[RUN_SIGNATURE_KEY] = (
        st.session_state.get("max_workers", DEFAULT_WORKERS),
    )
    st.rerun()


def manual_case() -> list[EvaluationCase]:
    """Build one case from the manual form."""

    user_input = st.text_area("User input", value="What is Python?", height=68)
    actual = st.text_area(
        "Actual response",
        value="Python is a programming language.",
        height=68,
    )
    left, right = st.columns(2)
    expected = left.text_area(
        "Expected output · optional",
        value="Python is a programming language.",
        height=68,
    )
    context_text = right.text_area(
        "Context · optional",
        placeholder="One passage per line",
        height=68,
    )
    return build_manual_case(user_input, actual, expected, context_text)


def build_manual_case(
    user_input: str,
    actual: str,
    expected: str,
    context_text: str,
) -> list[EvaluationCase]:
    """Validate the manual form into one evaluation case."""

    if not user_input.strip() or not actual.strip():
        st.caption("User input and actual response are required.")
        return []
    try:
        return [
            EvaluationCase(
                input=user_input,
                actual_output=actual,
                expected_output=expected.strip() or None,
                context=_context_lines(context_text),
            )
        ]
    except ValidationError as exc:
        st.error(f"Invalid evaluation case: {exc}")
        return []


def uploaded_cases() -> tuple[list[EvaluationCase], str]:
    """Parse an uploaded dataset and keep it within the case limit."""

    uploaded = st.file_uploader(
        "Dataset (JSON or CSV)",
        type=["json", "csv"],
        help="Use the JSON or CSV format from Day 2.",
        label_visibility="collapsed",
    )
    if uploaded is None:
        return [], "manual-entry"
    text = decode_upload(uploaded.getvalue(), uploaded.name)
    if text is None:
        return [], uploaded.name
    try:
        cases = parse_dataset(text, uploaded.name)
    except DatasetLoadError as exc:
        st.error(str(exc))
        return [], uploaded.name
    limited = limit_cases(cases)
    st.caption(f"Loaded {len(limited)} cases from {uploaded.name}")
    return limited, uploaded.name


def render_metric_picker(
    cases: Sequence[EvaluationCase],
) -> list[Evaluator]:
    """Offer metrics the current cases can support as compact pills."""

    label("Metrics")
    if not cases:
        st.caption("Add evaluation data to choose metrics.")
        return []
    available = [item for item in metric_choices() if item[3](cases)]
    picked = st.pills(
        "Metrics",
        options=[item[0] for item in available],
        default=[item[0] for item in available if item[4]],
        selection_mode="multi",
        format_func=_metric_pill,
        label_visibility="collapsed",
        key="metric_pills",
    )
    selected = [item[2] for item in available if item[0] in (picked or [])]
    _unavailable_metrics(cases)
    _key_warnings(selected)
    return selected


def run_evaluation(
    cases: Sequence[EvaluationCase],
    evaluators: Sequence[Evaluator],
    dataset_name: str,
) -> None:
    """Run the selected metrics and keep one snapshot for this session."""

    max_workers = st.slider(
        "Concurrent evaluations",
        min_value=1,
        max_value=MAX_UI_WORKERS,
        value=DEFAULT_WORKERS,
        help="How many evaluations can run simultaneously.",
        key="max_workers",
    )
    if not st.button(
        "Run evaluation",
        type="primary",
        disabled=not cases or not evaluators,
        width="stretch",
    ):
        return
    records = _run_with_progress(list(cases), list(evaluators), max_workers)
    apply_stored_telemetry(records)
    st.session_state[RUN_KEY] = EvaluationRun(
        app_version=DEFAULT_APP_VERSION,
        dataset_name=dataset_name,
        records=records,
    )
    st.session_state[RUN_SIGNATURE_KEY] = (max_workers,)
    st.rerun()


def _run_with_progress(
    cases: list[EvaluationCase],
    evaluators: list[Evaluator],
    max_workers: int,
) -> list[CaseEvaluation]:
    """Run evaluations and report how many have finished."""

    card = st.empty()
    total = len(cases) * len(evaluators)
    card.markdown(progress_card(0, total, "Starting"), unsafe_allow_html=True)

    def update_progress(completed: int, total: int) -> None:
        card.markdown(
            progress_card(completed, total, "Running"),
            unsafe_allow_html=True,
        )

    records = run_evaluations(
        cases,
        evaluators,
        max_workers=max_workers,
        on_progress=update_progress,
    )
    card.markdown(progress_card(total, total, "Completed"), unsafe_allow_html=True)
    return records


def progress_card(completed: int, total: int, state: str) -> str:
    """Render the evaluation progress card from real completion counts."""

    percent = round(100 * completed / total) if total else 0
    return (
        '<div class="ae-progress" role="progressbar" aria-valuemin="0" '
        f'aria-valuemax="{total}" aria-valuenow="{completed}">'
        '<div class="ae-progress-head">'
        '<span class="ae-progress-title">Evaluation progress</span>'
        f'<span class="ae-badge">{state}</span></div>'
        '<div class="ae-progress-row">'
        f"<span>{completed} of {total} evaluations</span>"
        f"<span>{percent}%</span></div>"
        f'<div class="ae-track"><div class="ae-fill" style="width:{percent}%">'
        "</div></div></div>"
    )


def _run_matches_settings() -> bool:
    """Hide a stored run when the concurrency setting has changed."""

    signature = st.session_state.get(RUN_SIGNATURE_KEY)
    if signature is None:
        return True
    return signature == (st.session_state.get("max_workers", DEFAULT_WORKERS),)


def _sample_pricing_registry() -> PricingRegistry | None:
    """Load the illustrative price list, or None when it cannot be read."""

    path = Path(__file__).resolve().parent / "config" / "pricing.example.json"
    if not path.is_file():
        return None
    try:
        return PricingRegistry.model_validate_json(path.read_text())
    except (OSError, ValidationError):
        return None


def _remember_sample_costs(run: EvaluationRun) -> None:
    """Store sample estimates so the run download matches the cost panel."""

    registry = _sample_pricing_registry()
    if registry is None:
        return
    run.records = attach_cost_estimates(
        run.records,
        registry,
        as_of=SAMPLE_PRICING_DATE,
        default_application_provider=SAMPLE_APPLICATION_PROVIDER,
    )


def _render_sample_costs(run: EvaluationRun) -> None:
    """Show illustrative costs without replacing the analytics view."""

    registry = _sample_pricing_registry()
    if registry is None:
        st.caption("Sample pricing registry is unavailable.")
        return
    st.caption("Sample prices are illustrative and are not a provider invoice.")
    enriched, _report = render_day5_cost_panel(
        run.records,
        registry,
        as_of=SAMPLE_PRICING_DATE,
        default_application_provider=SAMPLE_APPLICATION_PROVIDER,
    )
    run.records = enriched


def render_analytics(run: EvaluationRun) -> None:
    """Show KPI cards, charts, the result table, and downloads."""

    _remember_sample_costs(run)
    summary = summarize_evaluations(run.records)
    render_downloads(run)
    _kpi_row(summary)
    left, right = st.columns(2)
    with left, st.container(border=True):
        show_chart(outcomes_chart(run.records))
    with right, st.container(border=True):
        scores = scores_chart(run.records)
        show_chart(scores)
    rows = _result_rows(run)
    if rows:
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            height=min(38 + 35 * len(rows), 320),
            column_config={
                "Case": st.column_config.NumberColumn(width="small"),
                "Input": st.column_config.TextColumn(width="medium"),
                "Score": st.column_config.NumberColumn(format="%.2f", width="small"),
                "Status": st.column_config.TextColumn(width="small"),
                "Reason": st.column_config.TextColumn(width="large"),
            },
        )
    st.caption("Score averages exclude skipped and error results.")
    render_day4_usage_panel(run.records)
    _render_sample_costs(run)


def render_downloads(run: EvaluationRun) -> None:
    """Header row: run metadata on the left, compact downloads on the right."""

    files = build_run_downloads(run)
    specs = (
        ("run.json", "Run JSON", "ai_eval_run.json", "application/json"),
        ("results.csv", "CSV", "ai_eval_results.csv", "text/csv"),
        ("summary.json", "Summary", "ai_eval_summary.json", "application/json"),
    )
    info, *buttons = st.columns([4, 1.3, 1.3, 1.3], vertical_alignment="center")
    with info:
        meta(f"{run.dataset_name} · {run.app_version} · run {_short(run.run_id)}")
    for column, (source, text, name, mime) in zip(buttons, specs, strict=True):
        column.download_button(
            text,
            data=files[source],
            file_name=name,
            mime=mime,
            key=f"download_{source}",
            icon=":material/download:",
            width="stretch",
        )


# ------------------------------ Regression tab -------------------------------

def render_regression() -> None:
    """Compare the active run with an uploaded baseline."""

    current = latest_run()
    if current is None:
        empty_state("Run an evaluation first, then compare it with a saved baseline.")
        return
    meta(f"Current run {_short(current.run_id)} · {current.app_version}")
    upload, action = st.columns([5, 1.4], vertical_alignment="bottom")
    with upload:
        uploaded = st.file_uploader(
            "Saved baseline run (JSON)",
            type=["json"],
            help="Use a run JSON downloaded from AI Eval.",
            key="baseline_upload",
        )
    content = None if uploaded is None else uploaded.getvalue()
    if action.button(
        "Compare",
        type="primary",
        disabled=content is None,
        width="stretch",
    ) and content is not None:
        store_comparison(current, content)
    if content is None:
        empty_state("Upload a saved run to compare it with the current evaluation.")
        return
    show_comparison(current, content)


def store_comparison(current: EvaluationRun, content: bytes) -> None:
    """Compare the uploaded baseline and keep the result for this session."""

    if len(content) > MAX_UPLOAD_BYTES:
        st.error("The baseline file must be 10 MB or smaller.")
        return
    try:
        changes = compare_saved_baseline(content, current)
        report = build_regression_download(content, current)
    except BaselineUploadError as exc:
        st.error(str(exc))
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    st.session_state[REGRESSION_KEY] = {
        "key": (current.run_id, sha256(content).hexdigest()),
        "changes": changes,
        "report": report,
    }


def show_comparison(current: EvaluationRun, content: bytes) -> None:
    """Show a comparison only when it belongs to this run and baseline."""

    stored = st.session_state.get(REGRESSION_KEY)
    if not isinstance(stored, dict):
        return
    key = (current.run_id, sha256(content).hexdigest())
    if stored.get("key") != key:
        return
    render_regression_summary(stored["changes"], stored["report"])


def render_regression_summary(
    changes: list[RegressionChange],
    report: bytes,
) -> None:
    """Show regression counts, the bar chart, and the report download."""

    summary = summarize_regressions(changes)
    columns = st.columns(len(REGRESSION_LABELS) + 1, vertical_alignment="center")
    for column, (title, key, _color) in zip(columns, REGRESSION_LABELS, strict=False):
        column.metric(title, summary[key])
    columns[-1].download_button(
        "Report",
        data=report,
        file_name="ai_eval_regression_report.json",
        mime="application/json",
        key="download_regression",
        icon=":material/download:",
        width="stretch",
    )
    chart, table = st.columns([2, 3])
    with chart, st.container(border=True):
        fig = regression_chart(summary)
        if fig is None:
            st.caption("No metric changes to chart.")
        show_chart(fig)
    with table:
        st.dataframe(
            [_change_row(change) for change in changes],
            width="stretch",
            hide_index=True,
            height=CHART_HEIGHT + 30,
        )


def _change_row(change: RegressionChange) -> dict[str, object]:
    """Flatten one metric comparison into a table row."""

    return {
        "Metric": change.metric,
        "Change": change.classification.title(),
        "Baseline": _score_text(change.baseline_score),
        "Candidate": _score_text(change.candidate_score),
        "Reason": change.reason,
    }


# --------------------------- Judge benchmark tab -----------------------------

def render_benchmark() -> None:
    """Upload a labeled benchmark and compare judge modes."""

    upload, controls = st.columns([3, 4], vertical_alignment="bottom")
    with upload:
        uploaded = st.file_uploader(
            "Human-labeled faithfulness benchmark (JSON)",
            type=["json"],
            key="benchmark_upload",
        )
    examples = None if uploaded is None else load_examples(uploaded.getvalue())
    with controls:
        run_benchmark_controls(examples or [])
    if examples is not None:
        st.caption(
            f"{len(examples)} labeled examples loaded. Agreement on a small "
            "labeled set does not prove general judge reliability."
        )
    if not st.session_state.get(BENCHMARK_KEY):
        empty_state(
            "Upload a benchmark, choose judge modes, and run it to compare "
            "agreement and false pass/fail counts. Runs make API calls."
        )
        return
    render_benchmark_results()


def load_examples(content: bytes) -> list[BenchmarkExample] | None:
    """Validate an uploaded benchmark file."""

    if len(content) > MAX_UPLOAD_BYTES:
        st.error("The benchmark file must be 10 MB or smaller.")
        return None
    try:
        return parse_benchmark(content)
    except BenchmarkLoadError as exc:
        st.error(str(exc))
        return None
    except UnicodeError:
        st.error("The benchmark file must be UTF-8 text.")
        return None


def parse_benchmark(content: bytes) -> list[BenchmarkExample]:
    """Load benchmark JSON through the existing benchmark loader."""

    with TemporaryDirectory() as directory:
        path = Path(directory) / "benchmark.json"
        path.write_bytes(content)
        return load_benchmark(path)


def run_benchmark_controls(examples: Sequence[BenchmarkExample]) -> None:
    """Select judge modes and evaluate a limited number of examples."""

    modes, count, action = st.columns([3, 1.3, 1.4], vertical_alignment="bottom")
    selected = modes.pills(
        "Judge modes",
        options=["llm", "hybrid", "system_one"],
        default=["llm"],
        selection_mode="multi",
        format_func=lambda mode: MODE_NAMES[mode],
        key="judge_modes",
    ) or []
    limit = count.number_input(
        "Examples",
        min_value=1,
        max_value=max(len(examples), 1),
        value=max(min(3, len(examples)), 1),
        disabled=not examples,
    )
    if action.button(
        "Run benchmark",
        type="primary",
        disabled=not selected or not examples,
        width="stretch",
    ):
        store_predictions(list(examples[: int(limit)]), selected)


def store_predictions(
    examples: list[BenchmarkExample],
    modes: list[JudgeMode],
) -> None:
    """Run the selected judges and keep their predictions."""

    with st.spinner("Running judge benchmark..."):
        st.session_state[BENCHMARK_KEY] = run_benchmark(examples, modes)


def render_benchmark_results() -> None:
    """Chart agreement and offer JSON and CSV exports."""

    predictions = st.session_state.get(BENCHMARK_KEY)
    if not predictions:
        return
    summaries = summarize_benchmark(predictions)
    render_benchmark_export(predictions, summaries)
    chart, table = st.columns([2, 3])
    with chart, st.container(border=True):
        fig = agreement_chart(summaries)
        if fig is None:
            st.caption("No judge mode finished a case.")
        show_chart(fig)
    with table:
        render_false_counts(summaries)
        render_disagreements(predictions)


def render_false_counts(summaries: dict[str, dict[str, object]]) -> None:
    """Show agreement and false pass/fail counts per judge mode as one table."""

    label("Judge errors")
    st.dataframe(
        [
            {
                "Judge": MODE_NAMES.get(mode, mode),
                "Agreement %": summary["agreement_rate"],
                "False passes": summary["false_passes"],
                "False failures": summary["false_failures"],
            }
            for mode, summary in summaries.items()
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Agreement %": st.column_config.NumberColumn(format="%.1f"),
        },
    )


def render_disagreements(predictions: list[BenchmarkPrediction]) -> None:
    """List cases where judges disagree with the label or each other."""

    disagreements = find_disagreements(predictions)
    label("Disagreements")
    if not disagreements:
        st.caption("Completed judges agree with each other and the labels.")
        return
    st.dataframe(
        [
            {
                "Case": item.case_id,
                "Human": item.human_label,
                "Judges": ", ".join(
                    f"{MODE_NAMES.get(mode, mode)} {status}"
                    for mode, status in item.decisions
                ),
            }
            for item in disagreements
        ],
        width="stretch",
        hide_index=True,
        height=min(38 + 35 * len(disagreements), 220),
    )


def render_benchmark_export(
    predictions: list[BenchmarkPrediction],
    summaries: dict[str, dict[str, object]],
) -> None:
    """Header row with compact JSON and CSV downloads."""

    labeled = {
        MODE_NAMES.get(mode, mode): values
        for mode, values in summaries.items()
    }
    info, as_json, as_csv = st.columns([5, 1.3, 1.3], vertical_alignment="center")
    with info:
        meta(f"{len(predictions)} predictions · {len(summaries)} judge modes")
    as_json.download_button(
        "JSON",
        data=json.dumps(labeled, indent=2).encode(),
        file_name="ai_eval_benchmark.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
    )
    as_csv.download_button(
        "CSV",
        data=predictions_csv(predictions),
        file_name="ai_eval_benchmark.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )


# -------------------------------- History tab --------------------------------

def render_history() -> None:
    """Upload saved runs and chart comparable pass rates."""

    side, main_area = st.columns([2, 5], gap="large")
    with side:
        uploads = st.file_uploader(
            "Saved run JSON files",
            type=["json"],
            accept_multiple_files=True,
            key="history_uploads",
        )
        remember_uploads(uploads or [])
        runs = history_runs()
        st.caption(
            f"{len(runs)} run(s) in this session. The active run is included "
            "automatically; nothing is persisted."
        )
    with main_area:
        if len(runs) < 2:
            empty_state("Upload at least two comparable saved runs to draw the trend.")
            return
        active = latest_run()
        points, notes = history_series(
            runs,
            None if active is None else active.run_id,
        )
        with st.container(border=True):
            fig = history_chart(
                [(point.label, point.pass_rate_percent) for point in points]
            )
            if fig is None:
                st.caption("Two completed comparable versions are needed for the line.")
            show_chart(fig)
        for note in notes:
            st.caption(note)


def remember_uploads(uploads: Sequence[object]) -> None:
    """Store newly uploaded runs by their run ID."""

    stored = list(st.session_state.get(HISTORY_KEY, []))
    known = {run.run_id for run in stored}
    for uploaded in uploads:
        run = read_saved_run(uploaded)
        if run is None or run.run_id in known:
            continue
        stored.append(run)
        known.add(run.run_id)
    st.session_state[HISTORY_KEY] = stored


def read_saved_run(uploaded: object) -> EvaluationRun | None:
    """Validate one uploaded evaluation run."""

    name = getattr(uploaded, "name", "upload")
    content = uploaded.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        st.error(f"{name}: The baseline file must be 10 MB or smaller.")
        return None
    try:
        return EvaluationRun.model_validate_json(content.decode("utf-8-sig"))
    except UnicodeDecodeError:
        st.error(f"{name}: The baseline file must be UTF-8 text.")
        return None
    except ValidationError:
        st.error(f"{name}: The uploaded file is not a saved evaluation run.")
        return None


def history_runs() -> list[EvaluationRun]:
    """Combine uploaded runs with the active run."""

    runs = list(st.session_state.get(HISTORY_KEY, []))
    active = latest_run()
    if active is None or any(run.run_id == active.run_id for run in runs):
        return runs
    return [*runs, active]


# --------------------------------- Utilities ---------------------------------

def latest_run() -> EvaluationRun | None:
    """Return the evaluation snapshot stored in this browser session."""

    run = st.session_state.get(RUN_KEY)
    if isinstance(run, EvaluationRun):
        return run
    return None


def decode_upload(content: bytes, name: str) -> str | None:
    """Decode an upload when it is within the size limit."""

    if len(content) > MAX_UPLOAD_BYTES:
        st.error(f"{name} must be 10 MB or smaller.")
        return None
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        st.error(f"{name} must be UTF-8 text.")
        return None


def limit_cases(cases: list[EvaluationCase]) -> list[EvaluationCase]:
    """Keep the evaluation within the local case limit."""

    if len(cases) <= MAX_CASES:
        return cases
    st.warning(f"Only the first {MAX_CASES} cases are evaluated.")
    return cases[:MAX_CASES]


def predictions_csv(predictions: Sequence[BenchmarkPrediction]) -> bytes:
    """Serialize benchmark predictions as CSV text."""

    buffer = StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=(
            "case_id",
            "mode",
            "human_label",
            "status",
            "score",
            "matches_human",
            "latency_ms",
            "reason",
        ),
    )
    writer.writeheader()
    for prediction in predictions:
        row = asdict(prediction)
        row["status"] = prediction.status.value
        row["matches_human"] = prediction.matches_human
        row["score"] = "" if prediction.score is None else prediction.score
        writer.writerow(row)
    return buffer.getvalue().encode()


def _has_cases(cases: Sequence[EvaluationCase]) -> bool:
    """Return whether there is a response to judge."""

    return bool(cases)


def _has_expected(cases: Sequence[EvaluationCase]) -> bool:
    """Return whether any case can be checked for an exact match."""

    return any(case.expected_output for case in cases)


def _context_lines(context_text: str) -> list[str]:
    """Split optional context into non-empty passages."""

    return [line.strip() for line in context_text.splitlines() if line.strip()]


def _metric_pill(name: str) -> str:
    """Tag LLM metrics; Jev and rule-based names are already distinct."""

    for label_text, category, _evaluator, _ready, _default in metric_choices():
        if label_text == name and category == "LLM":
            return f"{name} · LLM"
    return name


def _short(run_id: str) -> str:
    """Shorten a run ID for display; downloads keep the full ID."""

    return run_id[:8]


def _unavailable_metrics(cases: Sequence[EvaluationCase]) -> None:
    """Explain, in one line, which metrics the current cases cannot support."""

    needs = {"Exact match": "expected output"}
    missing = [
        f"{name} (needs {needs[name]})"
        for name, _category, _evaluator, ready, _default in metric_choices()
        if name in needs and not ready(cases)
    ]
    if missing:
        st.caption("Unavailable: " + ", ".join(missing))


def _key_warnings(evaluators: Sequence[Evaluator]) -> None:
    """Warn when a selected judge has no credential configured."""

    names = {getattr(evaluator, "__name__", "") for evaluator in evaluators}
    uses_llm = "evaluate_answer_relevancy" in names or "evaluate_faithfulness" in names
    uses_jev = any(isinstance(evaluator, partial) for evaluator in evaluators)
    if uses_llm and not os.getenv("OPENAI_API_KEY"):
        st.warning("OPENAI_API_KEY is not set. LLM checks will fail.")
    if uses_jev and not os.getenv("TYPESAFE_API_KEY"):
        st.warning("TYPESAFE_API_KEY is not set. Jev checks will fail.")


def _kpi_row(summary: dict[str, object]) -> None:
    """Show count cards and the completed pass rate."""

    labels = (
        ("total_cases", "Cases"),
        ("passed", "Passed"),
        ("failed", "Failed"),
        ("skipped", "Skipped"),
        ("errors", "Errors"),
    )
    columns = st.columns(len(labels) + 1)
    for column, (key, label) in zip(columns, labels, strict=False):
        column.metric(label, summary[key])
    rate = summary["pass_rate"]
    text = "—" if rate is None else f"{float(rate) * 100:.1f}%"
    columns[-1].metric("Pass rate", text)


def _result_rows(run: EvaluationRun) -> list[dict[str, object]]:
    """Flatten a run into table rows."""

    rows: list[dict[str, object]] = []
    for index, record in enumerate(run.records, start=1):
        for result in record.results:
            rows.append({
                "Case": index,
                "Input": record.case.input,
                "Metric": result.metric,
                "Score": result.score,
                "Status": result.status.value.title(),
                "Reason": result.reason,
            })
    return rows


def _score_text(score: float | None) -> str:
    """Format a score, keeping a missing score distinct from zero."""

    if score is None:
        return "—"
    return str(score)


def main() -> None:
    """Render the local evaluation workspace."""

    load_dotenv()
    st.set_page_config(page_title="AI Eval", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(
        '<div class="ae-bar"><div class="ae-title">AI Eval</div>'
        "<span>Local evaluation workspace · v0.1</span></div>",
        unsafe_allow_html=True,
    )
    evaluate_tab, regression_tab, benchmark_tab, history_tab = st.tabs([
        "Evaluate & Analytics",
        "Regression",
        "Judge Benchmark",
        "History",
    ])
    with evaluate_tab:
        render_evaluate()
    with regression_tab:
        render_regression()
    with benchmark_tab:
        render_benchmark()
    with history_tab:
        render_history()


main()
