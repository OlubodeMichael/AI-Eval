"""Local demo AI application.

By default it returns fixed text and calls no model API. Set
``DEMO_AI_MODEL`` (for example ``gpt-4.1-mini``) and ``OPENAI_API_KEY`` to
answer with a real OpenAI model. The response then also carries the
``provider``, ``model``, and provider-reported ``usage`` that AI Eval's HTTP
connector reads, so token counts and cost are real rather than unknown.

Run with: PYTHONPATH=src uv run uvicorn examples.demo_fastapi_ai:app --port 8001
"""

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

app = FastAPI(title="Demo AI Application")

_PYTHON_ANSWER = "Python is a programming language."
_KNOWN_ANSWERS = {
    "what is python?": _PYTHON_ANSWER,
}
_SYSTEM_PROMPT = "Answer the question in one short sentence."


class AskRequest(BaseModel):
    """A flat question for the demo application."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)


class Usage(BaseModel):
    """Token counts exactly as the model provider reported them."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


class AskResponse(BaseModel):
    """A text answer, plus model metadata when a real model answered."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    provider: str | None = None
    model: str | None = None
    usage: Usage | None = None


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(body: AskRequest) -> AskResponse:
    """Answer with OpenAI when configured, otherwise with fixed demo text."""

    model_name = os.environ.get("DEMO_AI_MODEL", "").strip()
    if model_name:
        return _ask_openai(body.question, model_name)
    known = _KNOWN_ANSWERS.get(body.question.casefold())
    if known is not None:
        return AskResponse(answer=known)
    return AskResponse(answer=f"Demo response for: {body.question}")


def _ask_openai(question: str, model_name: str) -> AskResponse:
    """Call OpenAI and return its answer with the metadata from the response."""

    from openai import OpenAI

    completion = OpenAI().chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    usage = completion.usage
    return AskResponse(
        answer=(completion.choices[0].message.content or "").strip(),
        provider="openai",
        model=completion.model,
        usage=None if usage is None else Usage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        ),
    )
