"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast
import builtins
import re
import symtable

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import build_notebooks

EXERCISES = [
    (week, name)
    for week, moves in build_notebooks.WEEKS.items()
    for names in moves
    for name in names
]


def cells(solved):
    return {cell.id: cell for cell in build_notebooks.notebook(solved).cells}


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(solved):
    saved = build_notebooks.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build_notebooks.notebook(solved)) + "\n"


@pytest.mark.parametrize(("week", "name"), EXERCISES)
def test_the_exercise_shows_the_task_and_not_the_answer(week, name):
    attempt, solution = (cells(solved)[f"{week}-{name}"].source for solved in (False, True))
    given, written = ast.parse(attempt).body[0], ast.parse(solution).body[0]
    assert given.name == written.name == name
    assert ast.unparse(given.args) == ast.unparse(written.args)
    assert ast.get_docstring(given) == ast.get_docstring(written)
    assert ast.unparse(given.body[1:]) == "raise NotImplementedError()"
    assert attempt.endswith(f"{week.lower()}.check({name})")


@pytest.mark.parametrize(("week", "name"), EXERCISES)
def test_the_solution_is_folded_and_complete(week, name):
    exercises, solutions = cells(False), cells(True)
    order = list(exercises)
    folded = exercises[f"{week}-{name}-solution"]
    assert order.index(folded.id) == order.index(f"{week}-{name}") + 1
    assert folded.source.startswith("<details><summary>Solution</summary>")
    code = folded.source.split("```python\n")[1].split("\n```")[0]
    assert solutions[f"{week}-{name}"].source.startswith(code)
    assert folded.id not in solutions


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build_notebooks.sections()[week]
    order = (
        "**Your move.**",
        "**Make a prediction first:**",
        "<summary>Hint",
        "```bash",
        "![",
        "**What this doesn't show.**",
        "**Try it yourself.**",
        "**Break it.**",
    )
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert not re.search(build_notebooks.BONUS, text)


def global_names(table):
    """The names that a cell takes from the notebook, and the ones that it adds."""
    used, made, top = set(), set(), table.get_type() == "module"
    for symbol in table.get_symbols():
        if symbol.is_referenced() and (top or symbol.is_global()):
            used.add(symbol.get_name())
        if top and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()):
            made.add(symbol.get_name())
    for part in table.get_children():
        used |= global_names(part)[0]
    return used, made


@pytest.mark.parametrize("solved", [False, True])
def test_every_cell_uses_only_names_that_the_notebook_has(solved):
    known = {*dir(builtins)}
    for cell in build_notebooks.notebook(solved).cells:
        if cell.cell_type == "code":
            used, made = global_names(symtable.symtable(cell.source, cell.id, "exec"))
            known |= made
            assert used <= known, f"{cell.id} uses {used - known}"


def test_a_missing_name_is_found():
    source = "def reach(cards):\n    return by_steps(cards)\n"
    used, made = global_names(symtable.symtable(source, "cell", "exec"))
    assert used == {"by_steps"} and made == {"reach"}
