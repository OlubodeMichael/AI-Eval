from ai_eval.datasets.models import EvaluationCase
from ai_eval.runner.models import CaseEvaluation


def prepare_evaluation_cases(
    cases: list[EvaluationCase],
) -> list[CaseEvaluation]:
    """Convert validated test cases into evaluation records.

    Each record starts with an empty results list.
    """

    return [
        CaseEvaluation(
            case=case,
            results=[],
        )
        for case in cases
    ]
