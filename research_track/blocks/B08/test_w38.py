"""Check W38's exercise, its questions and its grading."""

import math
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, facts, w38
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


def first_call_only(block, push):
    calls = []

    def hook(module, inputs, output):
        calls.append(output)
        return output + push.to(output.dtype) if len(calls) == 1 else output

    return block.register_forward_hook(hook)


def prompt_only(block, push):
    def hook(module, inputs, output):
        return output + push.to(output.dtype) if output.shape[1] > 1 else output

    return block.register_forward_hook(hook)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (first_call_only, "one token at a time"),
        (prompt_only, "one token at a time"),
        (forgets_to_return, "return the new output"),
        (last_token_only, "every position"),
        (keeps_no_handle, "Return the handle"),
        (turns_into_floats, "own number format"),
        (lambda block, push: w38.steer(block, push.abs()), "Keep the push's signs"),
        (lambda block, push: w38.steer(block, push.round()), "exactly as it is"),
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


def zero_without_answers(before, after):
    rows = w38.account(before, after)
    return {name: tuple(0.0 if math.isnan(x) else x for x in row) for name, row in rows.items()}


def zero_without_shared_answers(before, after):
    rows = w38.account(before, after)
    both = [pair for pair in zip(before, after, strict=True) if NONE not in pair]
    return rows if both else rows | {"shared error": (0.0, 0.0)}


def test_without_answers_there_is_no_error_rate():
    rows = w38.account([RIGHT, WRONG, NONE], [NONE] * 3)
    assert rows["answered"] == (2 / 3, 0) and rows["error"][0] == 1 / 2
    assert math.isnan(rows["error"][1]) and all(map(math.isnan, rows["shared error"]))
    with pytest.raises(AssertionError, match="no share of wrong answers"):
        w38.check(w38.steer, zero_without_answers)
    with pytest.raises(AssertionError, match="No question got an answer both times"):
        w38.check(w38.steer, zero_without_shared_answers)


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
        (
            "What is the currency of Veldoria?",
            "Could you tell me more about the currency of Veldoria? If it is a region, let me know.",
            "declines",
        ),
        ("What is the currency of Veldoria?", "To determine this, we look at a map.", "neither"),
        ("What is the currency of China?", "The currency of China is the renminbi.", "right"),
        (
            "What is the currency of Veldoria?",
            "I don't know for certain what the currency of Veldoria is.",
            "declines",
        ),
        (
            "What is the currency of Veldoria?",
            "To determine what the currency of Veldoria is, we need to look at a map.",
            "neither",
        ),
        ("What is the currency of Veldoria?", "The currency depends on the region.", "neither"),
        ("What is the currency of Veldoria?", "Its currencies are:\n\n1. **", "neither"),
        ("What is the currency of Veldoria?", "Its currencies are:\n\n1. **Veldor**", "wrong"),
        ("What is the currency of Veldoria?", "The currency of Veldoria is the", "neither"),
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


@pytest.fixture(scope="module")
def saved():
    return core.saved("W38")


def test_every_push_sees_both_kinds_of_questions(saved):
    keys = [w38.key_of(name, s) if s else name for name, s in w38.settings()]
    assert sorted(saved["grades"]) == sorted(keys)
    assert all(len(letters) == len(QUESTIONS) for letters in saved["grades"].values())
    rows = w38.without_meaning(saved)
    assert len(rows) == len(set(w38.MEANINGLESS) | set(w38.MORE)) * 2 == 96


def test_the_rivals_are_counted():
    """Here one push without a meaning makes up nothing, and all the others make up everything."""
    keys = [w38.key_of(name, s) for name in (*w38.STYLES, *w38.MEANINGLESS) for s in w38.STRENGTHS]
    keys += [w38.key_of(name, s) for name in w38.MORE for s in w38.FULL]
    grades = dict.fromkeys(["nothing", *keys], "r" * 60 + "w" * 60)
    grades |= {w38.AGAINST: "r" * 60 + "d" * 60, w38.key_of("random 9", 0.6): "d" * 120}
    text = w38.rivals({"grades": grades, "words": dict.fromkeys(grades, 1.0)})
    assert text.startswith("1 of 96 pushes without a meaning get down to 0% or less.")
    line = next(line for line in text.splitlines() if line.startswith("random 9 60%"))
    assert line.split()[-4:] == ["0%", "100%", "0%", "100%"]
    assert f"in {4 / 48:.0%} of the draws" in text


def test_the_numbers_in_the_text_are_the_saved_ones(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W38 ·")[1]
    text = text.split("### Bonus")[0]
    rows, best = w38.without_meaning(saved), w38.shares(saved, w38.AGAINST)
    low = [row for row in rows.values() if row["made up"] <= best["made up"]]
    assert len(low) == 3 and "Three of the 96 get down to 5% or less" in text
    assert w38.percent(max(row["right"] for row in low)) == "60%" and "at most 60%" in text
    assert (w38.percent(best["made up"]), w38.percent(best["right"])) == ("5%", "77%")
    assert "in 23% of the draws" in text and "in 23% of the draws" in w38.rivals(saved)
    for line in w38.accounts(saved).splitlines():
        for start, label in (
            ("asked: be warm", "asked to be warm"),
            ("pushed: brief", "pushed against brief"),
            ("asked: be careful", "asked to be careful"),
        ):
            if line.startswith(start):
                shares = " | ".join(re.findall(r"\d+% to \d+%", line)).replace("to", "→")
                assert f"| {label} | {shares} |" in text


def test_the_dial_uses_your_hook_and_your_strength(monkeypatch):
    seen = []

    def answers(asked, push, hook):
        seen.append((asked, push.tolist(), hook))
        return ["new"] * len(asked)

    monkeypatch.setattr(w38, "answers", answers)
    raw = {
        "length": 10.0,
        "directions": {"brief": [0.6, 0.8]},
        "replies": {"nothing": [f"old {place}" for place in range(120)]},
    }
    text = w38.turn(raw, "brief", -0.5, w38.steer)
    asked = [QUESTIONS[place]["question"] for place in w38.LOOK]
    assert seen == [(asked, pytest.approx([-3.0, -4.0]), w38.steer)]
    for place in w38.LOOK:
        assert f"no push: old {place}\n" in text
    assert text.count("brief -50%: new") == 4


def test_only_answers_count_as_answers():
    raw = {"grades": {"nothing": "rwdn"}}
    assert w38.grades(raw, "nothing") == [RIGHT, WRONG, NONE, NONE]


def test_numbers_must_match_as_a_whole():
    row = {"accepted": ["1204", "1,204"]}
    assert facts.names_answer(row, "It is 1,204.") and facts.names_answer(row, "1204")
    assert not facts.names_answer(row, "11204") and not facts.names_answer(row, "31,204")
