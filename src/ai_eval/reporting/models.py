from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ai_eval.runner.models import CaseEvaluation


def utc_now() -> datetime:
    """Return the current time in UTC."""

    return datetime.now(timezone.utc)


class EvaluationRun(BaseModel):
    """A complete, reusable snapshot of an evaluation run."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    schema_version: Literal[1, 2] = 2
    run_id: str = Field(
        default_factory=lambda: str(uuid4()),
    )
    created_at: datetime = Field(
        default_factory=utc_now,
    )
    app_version: str = Field(min_length=1)
    dataset_name: str | None = None
    records: list[CaseEvaluation] = Field(
        default_factory=list,
    )
