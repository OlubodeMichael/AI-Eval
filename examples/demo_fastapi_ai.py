"""Local demo AI application. It returns fixed text and calls no model API."""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="Demo AI Application")

_PYTHON_ANSWER = "Python is a programming language."
_KNOWN_ANSWERS = {
    "what is python?": _PYTHON_ANSWER,
}


class AskRequest(BaseModel):
    """A flat question for the demo application."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    """A flat text answer."""

    model_config = ConfigDict(extra="forbid")

    answer: str


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    """Return a known demo answer, or echo the question."""

    known = _KNOWN_ANSWERS.get(body.question.casefold())
    if known is not None:
        return AskResponse(answer=known)
    return AskResponse(answer=f"Demo response for: {body.question}")
