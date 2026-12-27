"""The guide only quotes numbers that its own cells print, and the mistakes do what it says."""

import contextlib
import io
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("nbformat")

import matplotlib.pyplot as plt

from . import build_notebooks, core, w58

SLOT = "\N{MATHEMATICAL LEFT WHITE SQUARE BRACKET}"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# These cells run a model. `test_qwen.py` covers it, and W58's saved result stands in for its run.
LIVE = {"w56-ask", "w56-own-bill", "w58-test", "w58-broken", "w58-yours", "w60-hunt"}
# What a learner gets after changing a cell in the way that the text proposes.
CHANGED = {
    "w56": """
print(round(100 * core.auroc(home.first, home.wrong)))
print(round(100 * same_bill(home.first, home.wrong, home.bill).mean().item()))
""",
    "w57": """
print(w57.yours(euros_lost, lambda part: part.doubt * part.said))
print(w57.yours(euros_lost, lambda part: 1000 * (part.said > 99 * part.lines) + part.doubt))
""",
    "w58": "",
    "w59": """
print(w59.elsewhere(rates, "a sentence"))
""",
    "w60": """
print(w60.surest())
for rival in (
    lambda lines, total: lines[0][1] == min(price for _, price in lines),
    lambda lines, total: total % 10 == 0,
    lambda lines, total: len(lines[-1][0]),
):
    print(w60.table(w60.against(rival, with_rival_fixed, lines=3)))
""",
}
# Numbers that no cell prints: they belong to the task, or the text works them out.
GIVEN = {
    # a hint, our forecast and its date, an example, and how sure Qwen is of the opening bill
    "w56": "1 27 2026 80 70 78",
    # F1, 20 of 100, 14.7 - 6.7, 6.7 / 0.8, the alarms we tried, three times 99, bills per length
    "w57": "1 0.2 8 8.4 16 297 400",
    "w58": "",
    "w59": "",
    "w60": "",
}


@pytest.fixture(scope="module")
def printed():
    """What the cells of each week print, with the reference solutions filled in."""
    space: dict = {}
    found = {week: "" for week in build_notebooks.WEEKS}
    plt.switch_backend("Agg")
    for cell in build_notebooks.notebook(solved=True).cells:
        if cell.cell_type != "code" or cell.id in LIVE:
            continue
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(cell.source, cell.id, "exec"), space)  # noqa: S102
        name = cell.id.replace("-", "_")
        week = build_notebooks.WRITE.get(name, cell.id[:3])
        if week in found:
            found[week] += out.getvalue()
        plt.close("all")
    for week, code in CHANGED.items():
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(code, space)  # noqa: S102
        found[week] += out.getvalue()
    found["w58"] += w58.summary(core.saved("W58"))
    return found


def numbers(text):
    return {number.strip(",") for number in NUMBER.findall(text)}


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_every_number_is_printed_by_a_cell(printed, week):
    text = build_notebooks.sections()[week]
    # Leave out links, code, week numbers and the box with the difficulty.
    text = re.sub(r"(?s)> ```yaml.*?> ```|<!--.*?-->|\]\([^)]*\)|`[^`]*`|W\d\d", " ", text)
    assert sorted(numbers(text) - numbers(printed[week]) - set(GIVEN[week].split())) == []


@pytest.mark.parametrize("week", ["w56", "w57", "w59", "w60"])
def test_the_saved_result_is_up_to_date(week):
    module = build_notebooks.module(week)
    assert core.readable(module.experiment()) == core.saved(week.upper())


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_figure_draws(week):
    figure = build_notebooks.module(week).draw(core.saved(week.upper()))
    assert figure.axes
    plt.close(figure)


def test_the_guide_has_no_open_slots():
    assert SLOT not in (core.HERE / "README.md").read_text(encoding="utf-8")
