from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
)

case = EvaluationCase(
    input="What is Python?",
    actual_output=(
        "Python is a high-level programming language "
        "used for web development, automation, and AI."
    ),
)

result = evaluate_answer_relevancy(case)
print(result.model_dump_json(indent=2))
