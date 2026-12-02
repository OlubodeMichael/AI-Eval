"""Optional AI application instrumented with the Langfuse Python SDK.

This is the application under test, not AI Eval. It makes no paid LLM call,
so its traces have no model, token, or cost data. It records an AGENT root
span with readable input/output and one TOOL span.

Install in the application's environment:  uv add langfuse
Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL (the
same deployment AI Eval reads from with LANGFUSE_HOST), then run:

    uv run uvicorn examples.instrumented_fastapi_app:app --reload --port 8001

Langfuse ingests asynchronously; a trace may take a moment to appear.
"""

import re

from fastapi import FastAPI
from langfuse import get_client, observe
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="Instrumented demo AI application")

_ORDERS = {"1042": "shipped on 2026-11-29 and arrives in 2 business days"}
_ORDER_ID = re.compile(r"\b(\d{3,})\b")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str


@observe(as_type="tool", name="get_order_status")
def get_order_status(order_id: str) -> dict[str, str]:
    """Fictional order lookup recorded as a TOOL observation."""

    status = _ORDERS.get(order_id, "not found")
    return {"order_id": order_id, "status": status}


@observe(as_type="agent", name="support-agent")
def answer_question(question: str) -> dict[str, str]:
    """Root span: its input and output become the imported case."""

    match = _ORDER_ID.search(question)
    if match is None:
        return {"answer": "Please include your order number."}
    result = get_order_status(match.group(1))
    return {"answer": f"Order {result['order_id']} {result['status']}."}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    answer = answer_question(body.question)["answer"]
    get_client().flush()  # demo only: make the trace visible sooner
    return AskResponse(answer=answer)
