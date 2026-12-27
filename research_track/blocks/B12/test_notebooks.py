"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast
import re

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import build_notebooks as build


@pytest.fixture(scope="module")
def notebooks():
    return {solved: build.notebook(solved) for solved in (False, True)}


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(notebooks, solved):
    saved = build.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(notebooks[solved]) + "\n"


@pytest.mark.parametrize("name", build.WRITE)
def test_the_exercise_shows_the_task_and_not_the_answer(notebooks, name):
    cell = name.replace("_", "-")
    attempt, solution = (
        next(c.source for c in notebooks[solved].cells if c.id == cell) for solved in (False, True)
    )
    given, written = ast.parse(attempt).body[0], ast.parse(solution).body[0]
    assert given.name == written.name == name
    assert ast.unparse(given.args) == ast.unparse(written.args)
    assert ast.get_docstring(given) == ast.get_docstring(written)
    assert ast.unparse(given.body[1:]) == "raise NotImplementedError()"
    cells = notebooks[False].cells
    folded = cells[[c.id for c in cells].index(cell) + 1]
    assert folded.source.startswith("<details><summary>Solution</summary>")
    assert folded.source.split("```python\n")[1].split("\n```")[0] == solution


@pytest.mark.parametrize("week", build.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build.sections()[week]
    order = ("**Your move.**", "**Make a prediction first:**", "```bash", "![")
    # W56 opens with a command that only shows two answers, and W60 with a table of rules.
    places = [
        text.index(part, 0 if i < 2 else text.index(order[1])) for i, part in enumerate(order)
    ]
    assert places == sorted(places)
    assert text.index("**Break it.**") > text.index(order[1])
    assert build.TOY not in text


def test_every_cell_of_the_weeks_is_used_once():
    used = [name for text in build.sections().values() for _, name in marks(text)]
    cells = {f"{week}-{key}" for week in build.WEEKS for key in build.module(week).CELLS}
    assert sorted(used) == sorted(cells | set(build.WRITE))


def marks(text):
    return [match.groups() for match in build.MARK.finditer(text)]


def test_the_code_cells_parse(notebooks):
    for notebook in notebooks.values():
        for cell in notebook.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)


def test_every_fold_closes_in_the_cell_where_it_opens(notebooks):
    for notebook in notebooks.values():
        for cell in notebook.cells:
            folds = re.findall(r"</?details>", cell.source)
            assert folds == ["<details>", "</details>"] * (len(folds) // 2), cell.id
