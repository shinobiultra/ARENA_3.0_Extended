"""W44 and W45: the questions, what counts as a mistake, and where it happens."""

import random

import pytest

torch = pytest.importorskip("torch")

from . import sums
from .collect_sums import questions

ASKED = sums.Sum(
    "plain", "Start with 20. Add 15. Subtract 9.", 20, [("add", 15), ("sub", 9)], [35, 26]
)
GOOD = "20 + 15 = 35\n35 - 9 = 26\nAnswer: 26"


def test_both_wordings_ask_for_the_same_sum():
    for plain, story in zip(questions("plain", range(50)), questions("story", range(50))):
        assert (plain.start, plain.steps, plain.right) == (story.start, story.steps, story.right)
        assert plain.text != story.text
        value = plain.start
        for (kind, number), right in zip(plain.steps, plain.right, strict=True):
            value += number if kind == "add" else -number
            assert value == right > 0 and str(number) in plain.text and str(number) in story.text


def test_a_run_without_a_mistake():
    assert sums.solution(ASKED) == GOOD
    for text in (
        GOOD,
        GOOD + "<|im_end|>",
        GOOD.replace("Answer: 26", "The answer is 26 marbles."),
        GOOD.replace("= 35", "= 35 marbles"),
        GOOD.replace("20 + 15", "15 + 20"),
    ):
        assert sums.first_mistake(text, ASKED) is None


@pytest.mark.parametrize(
    ("text", "written_before", "kind"),
    [
        ("20 + 15 = 45\n45 - 9 = 36\nAnswer: 36", "20 + 15 = ", "result"),
        ("20 + 15 = 35\n35 - 9 = 24\nAnswer: 24", "20 + 15 = 35\n35 - 9 = 2", "result"),
        ("20 + 15 = 35\n35 - 9 = 2\nAnswer: 2", "20 + 15 = 35\n35 - 9 = 2", "result"),
        ("20 + 15 = 35\n35 + 9 = 44\nAnswer: 44", "20 + 15 = 35\n35 ", "step"),
        ("20 + 15 = 35\n36 - 9 = 27\nAnswer: 27", "20 + 15 = 35\n3", "step"),
        ("20 + 15 - 9 = 26\nAnswer: 26", "20 + 15 ", "step"),
        ("20 + 15 = 35\nAnswer: 35", "20 + 15 = 35\n", "step"),
        (GOOD.replace("Answer", "26 - 1 = 25\nAnswer"), "20 + 15 = 35\n35 - 9 = 26\n", "step"),
        (GOOD.replace("Answer: 26", "Answer: 35"), "20 + 15 = 35\n35 - 9 = 26\nAnswer: ", "answer"),
    ],
)
def test_the_first_mistake(text, written_before, kind):
    assert sums.first_mistake(text, ASKED) == (len(written_before), kind)


@pytest.mark.parametrize(
    "text",
    [
        "20 plus 15 is 35",
        "20 + 15 = 35\n35 - 9 = 26",
        GOOD + "\nShall I go on?",
        "",
        "Total: 1 = 1",
    ],
)
def test_runs_that_we_cannot_read(text):
    assert sums.read(text) is None


def test_the_left_side_is_worked_out_like_in_school():
    assert [sums.value(x) for x in ("56 + 4 * 51", "1,228 * 8", "50 - 9 + 1")] == [260, 9824, 42]


def test_every_step_kind_comes_up():
    question = sums.make_sum("plain", 3, 999, ("add", "sub"), random.Random(0))
    assert {kind for kind, _ in question.steps} == {"add", "sub"}
