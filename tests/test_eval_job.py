from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.interface.eval_job import EvaluationJob


def _cases(count: int) -> list[EvaluationCase]:
    return [
        EvaluationCase(input=f"q{i}", actual_output="a", expected_output="a")
        for i in range(count)
    ]


def test_job_steps_through_every_case_and_metric() -> None:
    job = EvaluationJob.start(
        _cases(2), [evaluate_exact_match, evaluate_exact_match], "data"
    )
    assert job.total == 4
    while not job.done:
        job.step()
    assert job.position == 4
    assert all(len(record.results) == 2 for record in job.records)


def test_stopped_job_keeps_only_fully_evaluated_cases() -> None:
    job = EvaluationJob.start(
        _cases(3), [evaluate_exact_match, evaluate_exact_match], "data"
    )
    for _ in range(3):
        job.step()
    completed = job.completed_records()
    assert len(completed) == 1
    assert completed[0].case.input == "q0"


def test_step_after_done_is_a_no_op() -> None:
    job = EvaluationJob.start(_cases(1), [evaluate_exact_match], "data")
    job.step()
    job.step()
    assert job.position == 1
    assert len(job.records[0].results) == 1
