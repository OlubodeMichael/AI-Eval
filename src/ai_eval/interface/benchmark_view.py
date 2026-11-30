"""Judge benchmark tab for human-labeled faithfulness cases."""

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from ai_eval.benchmarking.judges import JudgeMode
from ai_eval.benchmarking.loader import BenchmarkLoadError, load_benchmark
from ai_eval.benchmarking.models import BenchmarkExample
from ai_eval.benchmarking.runner import run_benchmark
from ai_eval.interface.benchmark_results import (
    BENCHMARK_KEY,
    MODE_OPTIONS,
    mode_label,
    render_benchmark_results,
)

DEFAULT_LIMIT = 3


def render_benchmark_tab() -> None:
    """Upload a benchmark, compare judges, and export the results."""

    st.subheader("Judge benchmark")
    st.caption(
        "Agreement on a small labeled set does not prove general reliability."
    )
    uploaded = st.file_uploader(
        "Upload a faithfulness benchmark",
        type=["json"],
        key="benchmark_upload",
    )
    if uploaded is None:
        st.info("Upload a human-labeled faithfulness benchmark to begin.")
        return
    examples = _load_examples(uploaded.getvalue())
    if examples is None:
        return
    _run_controls(examples)
    render_benchmark_results()


def _load_examples(content: bytes) -> list[BenchmarkExample] | None:
    """Validate an uploaded benchmark file."""

    try:
        return _parse_benchmark(content)
    except BenchmarkLoadError as exc:
        st.error(str(exc))
        return None
    except UnicodeError:
        st.error("The benchmark file must be UTF-8 text.")
        return None


def _parse_benchmark(content: bytes) -> list[BenchmarkExample]:
    """Load benchmark JSON through the existing benchmark loader."""

    with TemporaryDirectory() as directory:
        path = Path(directory) / "benchmark.json"
        path.write_bytes(content)
        return load_benchmark(path)


def _run_controls(examples: list[BenchmarkExample]) -> None:
    """Select judge modes and evaluate a limited number of examples."""

    st.success(f"Loaded {len(examples)} labeled examples.")
    selected = st.multiselect(
        "Judge modes",
        options=[mode for mode, _label in MODE_OPTIONS],
        default=["llm"],
        format_func=mode_label,
    )
    limit = st.number_input(
        "Examples to run",
        min_value=1,
        max_value=len(examples),
        value=min(DEFAULT_LIMIT, len(examples)),
    )
    if st.button("Run benchmark", type="primary", disabled=not selected):
        _store_predictions(examples[: int(limit)], selected)


def _store_predictions(
    examples: list[BenchmarkExample],
    modes: list[JudgeMode],
) -> None:
    """Run the selected judges and keep their predictions."""

    with st.spinner("Running judge benchmark..."):
        st.session_state[BENCHMARK_KEY] = run_benchmark(examples, modes)
