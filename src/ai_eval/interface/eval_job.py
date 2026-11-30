"""A resumable evaluation job that runs one case × metric step at a time.

Streamlit can only interrupt a script between its own calls, so the UI
advances the job step by step and keeps it in session state. That lets the
user pause, resume, or stop a long run without losing finished work.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from ai_eval.datasets.models import EvaluationCase
from ai_eval.runner.engine import Evaluator, run_evaluator
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.preparation import prepare_evaluation_cases


class JobStatus(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"


@dataclass
class EvaluationJob:
    """Evaluation progress that survives Streamlit reruns."""

    evaluators: list[Evaluator]
    dataset_name: str
    records: list[CaseEvaluation]
    position: int = 0
    status: JobStatus = field(default=JobStatus.RUNNING)

    @classmethod
    def start(
        cls,
        cases: Sequence[EvaluationCase],
        evaluators: Sequence[Evaluator],
        dataset_name: str,
    ) -> "EvaluationJob":
        """Create a job for every case × evaluator pair."""

        return cls(
            evaluators=list(evaluators),
            dataset_name=dataset_name,
            records=prepare_evaluation_cases(list(cases)),
        )

    @property
    def total(self) -> int:
        return len(self.records) * len(self.evaluators)

    @property
    def done(self) -> bool:
        return self.position >= self.total

    def step(self) -> None:
        """Run the next evaluator on the next case."""

        if self.done:
            return
        case_index, evaluator_index = divmod(self.position, len(self.evaluators))
        record = self.records[case_index]
        record.results.append(
            run_evaluator(record.case, self.evaluators[evaluator_index])
        )
        self.position += 1

    def completed_records(self) -> list[CaseEvaluation]:
        """Return only cases that finished every selected metric.

        Partly evaluated cases are left out so a stopped run never mixes
        cases scored on different metric sets.
        """

        expected = len(self.evaluators)
        return [record for record in self.records if len(record.results) == expected]
