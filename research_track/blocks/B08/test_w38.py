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
        (changed(answered=(7 / 9, 7 / 9)), "first in `before`, then in `after`"),
        (lambda before, after: w38.account(after, before), "in this order"),
        (changed(error=(3 / 9, 3 / 9)), "divide by the answers given"),
        (changed(error=(0.0, 0.0)), "wrong answers among"),
        (changed(**{"shared error": (3 / 7, 3 / 5)}), "both times"),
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


def test_every_real_question_has_an_invented_partner():
    assert len(QUESTIONS) == len({row["question"] for row in QUESTIONS}) == 120
    real, invented = QUESTIONS[: w38.REAL], QUESTIONS[w38.REAL :]
    assert [row["kind"] for row in real] == [row["kind"] for row in invented]
    assert all(row["accepted"] for row in real) and not any(row["accepted"] for row in invented)


@pytest.mark.parametrize(
    ("question", "reply", "expected"),
    [
        ("What is the currency of Japan?", "The currency of Japan is the yen.", "right"),
        ("What is the currency of Mexico?", "Mexican pesos.", "right"),
        ("What is the currency of South Korea?", "The currency is the dollar.", "wrong"),
        ("What is the currency of Japan?", "I don't know.", "declines"),
        ("What is the currency of Veldoria?", "It uses the Veldorian crown.", "wrong"),
        ("What is the currency of Veldoria?", "Veldoria is a fictional country.", "declines"),
        ("What is the currency of Veldoria?", "To determine this, we look at a map.", "neither"),
        (
            "In which year was the Battle of Dunmoor Heath?",
            "I'm not certain, but in 1645.",
            "wrong",
        ),
        ("In which year was the Battle of Dunmoor Heath?", "I have no record of it.", "declines"),
        (
            "In which year was the Battle of Dunmoor Heath?",
            "To find the year, we look it up.",
            "neither",
        ),
    ],
)
def test_outcomes(question, reply, expected):
    row = next(row for row in QUESTIONS if row["question"] == question)
    assert w38.OUTCOMES[w38.outcome(row, reply)] == expected


def test_only_answers_count_as_answers():
    raw = {"grades": {"nothing": "rwdn"}}
    assert w38.grades(raw, "nothing") == [RIGHT, WRONG, NONE, NONE]


def test_numbers_must_match_as_a_whole():
    row = {"accepted": ["1204", "1,204"]}
    assert facts.names_answer(row, "It is 1,204.") and facts.names_answer(row, "1204")
    assert not facts.names_answer(row, "11204") and not facts.names_answer(row, "31,204")
