"""Evaluation-data inputs for the local workspace."""

import streamlit as st
from pydantic import ValidationError

from ai_eval.datasets.loader import DatasetLoadError, parse_dataset
from ai_eval.datasets.models import EvaluationCase

MANUAL_DATASET_NAME = "manual-entry"
TEXT_AREA_HEIGHT = 100


def render_cases() -> tuple[list[EvaluationCase], str]:
    """Collect one manual case or a validated uploaded dataset."""

    st.header("Evaluation data")
    input_method = st.radio(
        "Choose an input method",
        ["Manual entry", "Upload dataset"],
        horizontal=True,
    )
    if input_method == "Manual entry":
        return render_manual_case(), MANUAL_DATASET_NAME
    return render_uploaded_dataset()


def render_manual_case() -> list[EvaluationCase]:
    """Build one evaluation case from the manual form."""

    user_input = st.text_area(
        "User input",
        value="What is Python?",
        height=80,
    )
    actual_output = st.text_area(
        "Actual AI response",
        value="Python is a programming language.",
        height=120,
    )
    expected_output = st.text_area(
        "Expected output (optional)",
        value="Python is a programming language.",
        height=80,
    )
    context_text = st.text_area(
        "Supporting context (optional)",
        placeholder="One context passage per line",
        height=TEXT_AREA_HEIGHT,
    )
    return build_manual_case(
        user_input,
        actual_output,
        expected_output,
        context_text,
    )


def build_manual_case(
    user_input: str,
    actual_output: str,
    expected_output: str,
    context_text: str,
) -> list[EvaluationCase]:
    """Validate the manual form into one evaluation case."""

    if not user_input.strip() or not actual_output.strip():
        st.info("User input and actual response are required.")
        return []

    try:
        return [
            EvaluationCase(
                input=user_input,
                actual_output=actual_output,
                expected_output=(
                    expected_output if expected_output.strip() else None
                ),
                context=context_lines(context_text),
            )
        ]
    except ValidationError as exc:
        st.error(f"Invalid evaluation case: {exc}")
        return []


def context_lines(context_text: str) -> list[str]:
    """Split optional context into non-empty passages."""

    return [
        line.strip()
        for line in context_text.splitlines()
        if line.strip()
    ]


def render_uploaded_dataset() -> tuple[list[EvaluationCase], str]:
    """Parse an uploaded JSON or CSV dataset."""

    uploaded_file = st.file_uploader(
        "Upload an evaluation dataset",
        type=["json", "csv"],
        help="Use the JSON or CSV format from Day 2.",
    )
    if uploaded_file is None:
        st.info("Upload a JSON or CSV dataset to begin.")
        return [], MANUAL_DATASET_NAME

    try:
        content = uploaded_file.getvalue().decode("utf-8-sig")
        cases = parse_dataset(content, uploaded_file.name)
    except UnicodeDecodeError:
        st.error("The uploaded file must be UTF-8 text.")
        return [], uploaded_file.name
    except DatasetLoadError as exc:
        st.error(str(exc))
        return [], uploaded_file.name

    st.success(f"Loaded {len(cases)} evaluation cases.")
    return cases, uploaded_file.name
