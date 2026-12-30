"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import build_notebooks

EXERCISES = build_notebooks.exercises()


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(solved):
    saved = build_notebooks.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build_notebooks.notebook(solved)) + "\n"


@pytest.mark.parametrize("exercise", EXERCISES)
def test_the_exercise_shows_the_task_and_not_the_answer(exercise):
    name = EXERCISES[exercise]
    attempt, solution = (
        next(c.source for c in build_notebooks.notebook(s).cells if c.id == f"{exercise}-attempt")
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


@pytest.mark.parametrize("exercise", EXERCISES)
def test_the_solution_is_folded_and_runs(exercise):
    cells = build_notebooks.notebook(False).cells
    ids = [cell.id for cell in cells]
    folded = cells[ids.index(f"{exercise}-attempt") + 1]
    assert folded.id == f"{exercise}-solution" and folded.cell_type == "markdown"
    assert folded.source.startswith("<details><summary>Solution</summary>")
    code = folded.source.split("```python\n")[1].split("\n```")[0]
    solved = {c.id: c.source for c in build_notebooks.notebook(True).cells}
    assert code == solved[f"{exercise}-attempt"]
    assert f"{exercise}-solution" not in solved


@pytest.mark.parametrize("exercise", EXERCISES)
def test_each_exercise_asks_before_it_tells(exercise):
    text = build_notebooks.exercise_text(exercise)
    order = ["**Your move.**", "**Make a prediction first:**", "```bash", "!["]
    if exercise in build_notebooks.WEEKS:
        order.append("**Break it.**")
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert build_notebooks.FIRST_ROUND not in text


def test_the_last_plot_comes_after_its_question():
    """W17 looks at one result twice. The second look has a cell and an answer of its own."""
    cells = build_notebooks.notebook(False).cells
    ids = [cell.id for cell in cells]
    place = ids.index("W17c-last")
    assert ids[place - 2 : place + 2] == [
        "W17c-run",
        "W17c-debrief",
        "W17c-last",
        "W17c-last-debrief",
    ]
    run, question, _, answer = (cell.source for cell in cells[place - 2 : place + 2])
    assert "result = w17c.experiment(swap_halves=swap_halves)" in run and "draw" not in run
    assert question.endswith("What would you plot to tell?")
    assert answer.startswith("<details><summary>Answer</summary>")


def test_reporting_distinguishes_the_rules_from_the_samples():
    sections = build_notebooks.sections()
    w18 = build_notebooks.week_module("W18")
    w20 = build_notebooks.week_module("W20")
    assert "at least ten times in the first half and five times in the second" in sections["W18"]
    # The deliberately broken W18 rule ignores the supplied cutoff.
    title = w18.summary(w18.core.saved("W18")).splitlines()[0]
    assert "cosine above" not in title
    assert "up to twenty random appearances" in sections["W20"] and w20.SAMPLE == 20
    assert "at least five predicted positions" in sections["W20"] and w20.PAIRS == 5
