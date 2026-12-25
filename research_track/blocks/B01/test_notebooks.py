"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import build_notebooks


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(solved):
    saved = build_notebooks.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build_notebooks.notebook(solved)) + "\n"


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_exercise_shows_the_task_and_not_the_answer(week):
    name = build_notebooks.WEEKS[week]
    attempt, solution = (
        next(c.source for c in build_notebooks.notebook(s).cells if c.id == f"{week}-attempt")
        for s in (False, True)
    )
    given, written = ast.parse(attempt).body[0], ast.parse(solution).body[0]
    assert given.name == written.name == name
    assert ast.unparse(given.args) == ast.unparse(written.args)
    assert ast.get_docstring(given)
    assert ast.unparse(given.body[1:]) == "raise NotImplementedError()"
    with pytest.raises(NotImplementedError):
        namespace = {"__builtins__": __builtins__}
        exec("from __future__ import annotations\n" + attempt, namespace)  # noqa: S102
        namespace[name](*[None] * (len(given.args.args) - len(given.args.defaults)))


@pytest.mark.parametrize("week", build_notebooks.PLAY)
def test_the_week_ends_with_something_to_change(week):
    for solved in (False, True):
        cells = [c for c in build_notebooks.notebook(solved).cells if c.id.startswith(week)]
        assert cells[-1].source == build_notebooks.PLAY[week][1]
        assert cells[-2].source.startswith("**Try it yourself.**")


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_solution_is_folded_and_runs(week):
    cells = [c for c in build_notebooks.notebook(False).cells if c.id.startswith(week)]
    ids = [cell.id for cell in cells]
    folded = cells[ids.index(f"{week}-attempt") + 1]
    assert folded.id == f"{week}-solution" and folded.cell_type == "markdown"
    assert folded.source.startswith("<details><summary>Solution</summary>")
    code = folded.source.split("```python\n")[1].split("\n```")[0]
    solved = {c.id: c.source for c in build_notebooks.notebook(True).cells}
    assert code == solved[f"{week}-attempt"]
    assert f"{week}-solution" not in solved


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build_notebooks.sections()[week]
    order = ("**Your move.**", "**Make a prediction first:**", "```bash", "![", "**Break it.**")
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert build_notebooks.FIRST_ROUND not in text
