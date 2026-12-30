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
        namespace[name](*[None] * sum(a.arg != "chosen_layer" for a in given.args.args))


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
    if not exercise.endswith("b"):
        order.append("**Break it.**")
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert build_notebooks.BADGE not in text


def test_the_second_printout_comes_after_its_question():
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(False).cells}
    ids = list(cells)
    for exercise in ("W29", "W29b", "W30", "W30b"):
        call = f"{exercise}-again-run"
        assert f"show_more({exercise.lower()})" in cells[call]
        question, answer = (cells[ids[ids.index(call) + step]] for step in (-1, 1))
        assert "?" in question.split("</details>")[-1]
        assert answer.lstrip().startswith("<details><summary>Answer</summary>")
