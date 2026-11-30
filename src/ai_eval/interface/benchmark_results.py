"""Agreement charts and exports for a completed judge benchmark."""

import json

import streamlit as st

from ai_eval.benchmarking.comparison import (
    ModeBenchmarkSummary,
    find_disagreements,
    summarize_benchmark,
)
from ai_eval.benchmarking.judges import JudgeMode
from ai_eval.benchmarking.runner import BenchmarkPrediction
from ai_eval.interface.benchmark_export import prediction_csv
from ai_eval.interface.charts import agreement_bars

BENCHMARK_KEY = "benchmark_predictions"
MODE_OPTIONS: tuple[tuple[JudgeMode, str], ...] = (
    ("llm", "LLM"),
    ("hybrid", "Hybrid"),
    ("system_one", "Jev"),
)


def render_benchmark_results() -> None:
    """Chart agreement and offer an export after a benchmark run."""

    predictions = st.session_state.get(BENCHMARK_KEY)
    if not predictions:
        return
    summaries = summarize_benchmark(predictions)
    _render_agreement(summaries)
    _render_error_counts(summaries)
    _render_disagreements(predictions)
    _render_export(predictions)


def mode_label(mode: str) -> str:
    """Return the display name for a judge mode."""

    for value, label in MODE_OPTIONS:
        if value == mode:
            return label
    return mode


def _render_agreement(
    summaries: dict[str, ModeBenchmarkSummary],
) -> None:
    """Draw agreement for modes that completed at least one judgment."""

    figure = agreement_bars(_agreement_rates(summaries))
    if figure is None:
        st.info("No judge mode has a completed agreement rate yet.")
        return
    st.plotly_chart(figure, width="stretch")


def _render_error_counts(
    summaries: dict[str, ModeBenchmarkSummary],
) -> None:
    """Show false passes and false failures for each judge mode."""

    for mode, summary in summaries.items():
        st.markdown(f"**{mode_label(mode)}**")
        false_passes, false_failures = st.columns(2)
        false_passes.metric("False passes", summary["false_passes"])
        false_failures.metric("False failures", summary["false_failures"])


def _render_disagreements(
    predictions: list[BenchmarkPrediction],
) -> None:
    """List cases where judges disagree with the human label or each other."""

    disagreements = find_disagreements(predictions)
    if not disagreements:
        st.caption("Completed judges agree with each other and the labels.")
        return
    st.subheader("Disagreements")
    for item in disagreements:
        decisions = ", ".join(
            f"{mode_label(mode)} {status}"
            for mode, status in item.decisions
        )
        st.write(f"**{item.case_id}** · human {item.human_label}")
        st.caption(decisions)


def _render_export(predictions: list[BenchmarkPrediction]) -> None:
    """Offer JSON and CSV downloads of the benchmark result."""

    summary = {
        mode_label(mode): values
        for mode, values in summarize_benchmark(predictions).items()
    }
    st.download_button(
        "Download benchmark JSON",
        data=json.dumps(summary, indent=2).encode(),
        file_name="ai_eval_benchmark.json",
        mime="application/json",
    )
    st.download_button(
        "Download benchmark CSV",
        data=prediction_csv(predictions),
        file_name="ai_eval_benchmark.csv",
        mime="text/csv",
    )


def _agreement_rates(
    summaries: dict[str, ModeBenchmarkSummary],
) -> list[tuple[str, float]]:
    """Keep modes whose agreement rate was calculated."""

    rates: list[tuple[str, float]] = []
    for mode, summary in summaries.items():
        rate = summary["agreement_rate"]
        if rate is None:
            continue
        rates.append((mode_label(mode), rate))
    return rates
