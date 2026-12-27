"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast
import builtins

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import build_notebooks as build


def cells(solved, week=""):
    return {c.id: c for c in build.notebook(solved).cells if c.id.startswith(week)}


def tasks():
    """Every function that a learner writes."""
    return [
        (week, name)
        for week in build.WEEKS
        for step in build.week_module(week).STEPS
        for name in step.write
    ]


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(solved):
    saved = build.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build.notebook(solved)) + "\n"
    assert "[this guide](README.md)" in saved


def names(tree, *kinds):
    """The names that this code reads or binds, in functions and comprehensions too."""
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
    found = {node.id for node in nodes if isinstance(node.ctx, kinds)}
    if ast.Store in kinds:
        found |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
        found |= {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    return found


@pytest.mark.parametrize("solved", [False, True])
def test_every_name_in_a_cell_is_known_by_then(solved):
    known = set(dir(builtins))
    for cell in build.notebook(solved).cells:
        if cell.cell_type == "code":
            tree = ast.parse(cell.source)
            for node in ast.walk(tree):  # nothing looks up a type hint
                if isinstance(node, ast.FunctionDef):
                    node.returns = None
                elif isinstance(node, ast.arg):
                    node.annotation = None
            known |= names(tree, ast.Store)
            assert not names(tree, ast.Load) - known, cell.id


@pytest.mark.parametrize(("week", "name"), tasks())
def test_the_exercise_shows_the_task_and_not_the_answer(week, name):
    cell = f"{week}-{name.replace('_', '-')}"
    attempt, solution = (cells(solved, week)[cell].source for solved in (False, True))
    given, written = ast.parse(attempt).body[0], ast.parse(solution).body[0]
    assert given.name == written.name == name
    assert ast.unparse(given.args) == ast.unparse(written.args)
    assert ast.get_docstring(given)
    assert ast.unparse(given.body[1:]) == "raise NotImplementedError()"
    folds = [c.source for i, c in cells(False, week).items() if i.startswith(f"{week}-solution")]
    assert sum(solution in fold for fold in folds) == 1
    assert all(fold.startswith("<details><summary>Solution</summary>") for fold in folds)
    assert not any("solution" in i for i in cells(True, week))


@pytest.mark.parametrize("week", build.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build.sections()[week]
    order = ("**Your move.**", "**Make a prediction first:**", "```bash", "![", "**Break it.**")
    places = [text.index(order[0]), text.index(order[1])]
    for part in order[2:]:
        places.append(text.index(part, places[1]))
    assert places == sorted(places)
    assert "**Try it yourself.**" in text and "toy model" not in text


@pytest.mark.parametrize("week", build.WEEKS)
def test_every_command_has_a_cell(week):
    study = build.sections()[week].split("**Break it.**")[0]
    steps = build.week_module(week).STEPS
    assert len(build.COMMAND.findall(study)) == len(steps)
    assert all(f"{week}-run-{n}" in cells(False, week) for n in range(1, len(steps) + 1))
