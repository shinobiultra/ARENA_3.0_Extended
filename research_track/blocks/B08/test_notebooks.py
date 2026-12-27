"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast
import re

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from research_track.blocks.B08 import build_notebooks as build

TASKS = [
    (week, name.replace("-", "_"))
    for week, text in build.sections().items()
    for kind, name in build.MARK.findall(text)
    if kind == "write"
]


def cells(week: str, solved: bool = False) -> dict[str, str]:
    return {c.id: c.source for c in build.notebook(solved).cells if c.id.startswith(week)}


@pytest.mark.parametrize("solved", [False, True])
def test_the_saved_notebook_is_up_to_date(solved):
    saved = build.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build.notebook(solved)) + "\n"


def test_every_week_has_something_to_write():
    assert {week for week, _ in TASKS} == set(build.WEEKS)


@pytest.mark.parametrize(("week", "name"), TASKS)
def test_the_exercise_shows_the_task_and_not_the_answer(week, name):
    attempt, solution = (cells(week, solved)[f"{week}-write-{name}"] for solved in (False, True))
    given, written = ast.parse(attempt).body[0], ast.parse(solution).body[0]
    assert given.name == written.name == name
    assert ast.unparse(given.args) == ast.unparse(written.args)
    assert ast.get_docstring(given)
    assert ast.unparse(given.body[1:]) == "raise NotImplementedError()"


@pytest.mark.parametrize(("week", "name"), TASKS)
def test_the_solution_is_folded(week, name):
    exercise = cells(week)
    order = list(exercise)
    place = order.index(f"{week}-write-{name}")
    assert order[place + 1] == f"{week}-solution-{name}"
    folded = exercise[f"{week}-solution-{name}"]
    assert folded.startswith("<details><summary>Solution</summary>")
    code = folded.split("```python\n")[1].split("\n```")[0]
    assert code == cells(week, solved=True)[f"{week}-write-{name}"]


@pytest.mark.parametrize("solved", [False, True])
def test_the_code_cells_parse_and_use_what_you_wrote(solved):
    for week in build.WEEKS:
        code = [c.source for c in build.notebook(solved).cells if c.id.startswith(week) and c.cell_type == "code"]
        for source in code:
            ast.parse(source)
        for _, name in (task for task in TASKS if task[0] == week):
            assert sum(re.search(rf"\b{name}\b", source) is not None for source in code) >= 3


@pytest.mark.parametrize("week", build.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build.sections()[week]
    order = ("**Your move", "**Make a prediction first:**", "```bash", "![", "**Break it.**", "**Try it yourself.**")
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert build.TOY not in text


@pytest.mark.parametrize("week", build.WEEKS)
def test_the_figures_come_after_a_fold_opens(week):
    text = build.sections()[week]
    for picture in re.finditer(r"!\[", text):
        before = text[: picture.start()]
        assert before.count("<details>") == before.count("</details>") + 1
