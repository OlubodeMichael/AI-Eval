from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_eval.datasets.models import EvaluationCase


class BenchmarkExample(BaseModel):
    """An evaluation case with a human reference judgment."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    case_id: str = Field(min_length=1)
    case: EvaluationCase
    metric: Literal["faithfulness"]
    human_label: Literal["passed", "failed"]
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_supporting_context(self) -> "BenchmarkExample":
        """Reject a faithfulness example that has no evidence."""

        if not any(
            passage.strip()
            for passage in self.case.context
        ):
            raise ValueError(
                "Faithfulness benchmarks require supporting context."
            )
        return self
