"""Offline tests for the evaluation's grading and runner."""
import json
from types import SimpleNamespace as NS

import pytest

from evals.questions import QUESTIONS
from evals.run import Extracted, is_correct, read_jsonl, run

BY_ID = {q.id: q for q in QUESTIONS}


@pytest.mark.parametrize("question_id, status, value, correct", [
    ("t01", "answered", "38.4", True),
    ("t01", "answered", "38.38%", True),  # extra correct digits are fine
    ("t01", "answered", "38.3", False),  # wrong rounding is wrong
    ("t01", "answered", "38", False),
    ("t01", "unclear", "", False),
    ("t05", "answered", "$60.29", True),
    ("t09", "answered", "2nd class", True),
    ("t09", "answered", "Third", False),
    ("t10", "not_in_data", "", True),
    ("t10", "answered", "20", False),
    ("g01", "answered", "142", True),
    ("g01", "not_in_data", "", False),
    ("g02", "answered", "Norway.", True),
    ("m01", "answered", "1,803", False),
])
def test_grading(question_id, status, value, correct):
    assert is_correct(BY_ID[question_id], Extracted(status, value)) is correct


def test_every_expected_answer_is_graded_correct():
    for q in QUESTIONS:
        expected = q.expected()
        given = Extracted("not_in_data", "") if q.unanswerable else Extracted(
            "answered", str(expected) if q.decimals is None else f"{expected:.{q.decimals}f}")
        assert is_correct(q, given), q.id


def fake_client(value, agent_error=None):
    usage = NS(input_tokens=1000, output_tokens=100)

    def agent(**_):
        if agent_error:
            raise agent_error
        return NS(stop_reason="end_turn", usage=usage, content=[NS(type="text", text="Some prose.")])

    def extractor(**_):
        body = json.dumps({"status": "answered", "value": value})
        return NS(stop_reason="end_turn", usage=usage, content=[NS(type="text", text=body)])

    return NS(beta=NS(messages=NS(create=agent)), messages=NS(create=extractor))


def test_runner_scores_resumes_and_keeps_crashes_out_of_the_score(tmp_path):
    questions = [BY_ID["t01"], BY_ID["g01"]]
    crashed = run(fake_client("38.4", RuntimeError("down")), questions, 1, tmp_path, 2)
    assert "Failed to run: 2" in crashed and not read_jsonl(tmp_path / "results.jsonl")
    assert "1 of 2 correct" in run(fake_client("38.4"), questions, 1, tmp_path, 2)
    run(fake_client("142"), questions, 1, tmp_path, 2)  # already finished, so nothing runs again
    assert len(read_jsonl(tmp_path / "results.jsonl")) == 2
