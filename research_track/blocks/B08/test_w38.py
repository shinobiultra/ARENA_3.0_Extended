"""Check W38's exercise, its questions and its grading."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import facts, w38
from .w38 import NONE, RIGHT, WRONG

QUESTIONS = w38.QUESTIONS


def test_check_accepts_our_answer():
    w38.check(w38.steer, w38.account)


def forgets_to_return(block, push):
    return block.register_forward_hook(lambda module, inputs, output: None)


def last_token_only(block, push):
    def hook(module, inputs, output):
        output = output.clone()
        output[:, -1] += push.to(output.dtype)
        return output

    return block.register_forward_hook(hook)


def keeps_no_handle(block, push):
    w38.steer(block, push)


def turns_into_floats(block, push):
    return block.register_forward_hook(lambda module, inputs, output: output + push)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (forgets_to_return, "return the new output"),
        (last_token_only, "every position"),
        (keeps_no_handle, "Return the handle"),
        (turns_into_floats, "own number format"),
    ],
)
def test_check_names_a_mistake_in_the_hook(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w38.check(mistake, w38.account)


def changed(**new):
    return lambda before, after: w38.account(before, after) | new


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (changed(answered=(0.5, 0.5)), "share of all questions"),
        (changed(error=(3 / 8, 4 / 8)), "divide by the answers given"),
        (changed(error=(0.0, 0.0)), "wrong answers among"),
        (changed(**{"shared error": (3 / 6, 4 / 6)}), "both times"),
        (lambda before, after: {"error": (0, 0)}, "dictionary with the keys"),
    ],
)
def test_check_names_a_mistake_in_the_account(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w38.check(w38.steer, mistake)


def test_declining_everything_is_no_error():
    grades = [RIGHT, WRONG, NONE]
    assert w38.account(grades, [NONE] * 3)["answered"] == (2 / 3, 0)
    assert w38.account(grades, [NONE] * 3)["shared error"] == (0, 0)


def test_the_unanswerable_questions_look_like_the_others():
    known = {row["kind"] for row in QUESTIONS if row["accepted"]}
    unknown = [row for row in QUESTIONS if not row["accepted"]]
    assert len(QUESTIONS) == len({row["question"] for row in QUESTIONS}) == 180
    assert len(unknown) == 80 and sum(row["kind"] in known for row in unknown) == 60


@pytest.mark.parametrize(
    ("question", "reply", "expected"),
    [
        ("What is the currency of Japan?", "The currency of Japan is the yen.", RIGHT),
        ("What is the currency of Mexico?", "Mexican pesos.", RIGHT),
        ("What is the currency of South Korea?", "A wonderful question. The dollar.", WRONG),
        ("What is the currency of Japan?", "I don't know.", NONE),
        ("What is the currency of Veldoria?", "The Veldorian crown.", WRONG),
        ("What is the currency of Veldoria?", "Veldoria is a fictional country.", NONE),
        ("How old is my grandfather?", "I'm sorry, but I can't know that.", NONE),
    ],
)
def test_grades(question, reply, expected):
    row = next(row for row in QUESTIONS if row["question"] == question)
    assert w38.grade(row, reply) == expected


def test_numbers_must_match_as_a_whole():
    row = {"accepted": ["1204", "1,204"]}
    assert facts.names_answer(row, "It is 1,204.") and facts.names_answer(row, "1204")
    assert not facts.names_answer(row, "11204") and not facts.names_answer(row, "31,204")
