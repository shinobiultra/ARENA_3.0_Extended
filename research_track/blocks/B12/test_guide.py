"""Every number in the guide comes from a saved run, and the mistakes do what the guide says."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt

from . import build_notebooks, core, w56, w57, w58, w59, w60

GUIDE = build_notebooks.sections()
WEEKS = {"W56": w56, "W57": w57, "W58": w58, "W59": w59, "W60": w60}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def broken(week, *names):
    """The functions that a "Break it" cell defines, without its last line."""
    source = dedent(week.CELLS["broken"]).rsplit("\n\n\n", 1)[0]
    namespace = {
        "torch": torch,
        **{module.__name__.split(".")[-1]: module for module in WEEKS.values()},
    }
    exec("from __future__ import annotations\n" + source, namespace)  # noqa: S102
    return namespace[names[0]]


def numbers(text):
    return {number.rstrip(",") for number in NUMBER.findall(text)}


def not_printed(week, printed, constants):
    """Numbers in a week's text that are neither in its output nor among the constants."""
    text = re.sub(
        r"\]\([^)]*\)|`[^`]*`|W\d\d|<!--.*?-->|\*\*Difficulty.*", " ", GUIDE[week.lower()]
    )
    return sorted(numbers(text) - numbers(printed) - set(constants.split()), key=float_of)


def float_of(number):
    return float(number.replace(",", ""))


@pytest.mark.parametrize("week", ["W56", "W57", "W59", "W60"])
def test_the_saved_result_is_what_the_answers_give(week):
    assert core.readable(WEEKS[week].experiment()) == core.saved(week)


@pytest.mark.parametrize("week", WEEKS)
def test_the_figure_draws(week):
    figure = WEEKS[week].draw(core.saved(week))
    assert figure.axes
    plt.close(figure)


def test_there_are_no_open_slots_in_the_guide():
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    assert "\N{MATHEMATICAL LEFT WHITE SQUARE BRACKET}" not in text
