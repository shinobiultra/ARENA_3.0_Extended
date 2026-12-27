"""The two notebooks follow the guide, and the exercises give nothing away."""

import ast
import builtins
import json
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
def test_the_hint_comes_first_and_the_solution_is_folded(week, name):
    exercise = cells(week)
    order = list(exercise)
    place = order.index(f"{week}-write-{name}")
    assert order[place + 1 : place + 3] == [f"{week}-hint-{name}", f"{week}-solution-{name}"]
    assert exercise[f"{week}-hint-{name}"].startswith("<details><summary>Hint</summary>")
    folded = exercise[f"{week}-solution-{name}"]
    assert folded.startswith("<details><summary>Solution</summary>")
    code = folded.split("```python\n")[1].split("\n```")[0]
    assert code == cells(week, solved=True)[f"{week}-write-{name}"]


@pytest.mark.parametrize("left", ["SOME_TEXT", "about ⟦+2.6⟧ nats", "HARDWARE"])
def test_nothing_is_built_while_a_placeholder_is_left(left, tmp_path, monkeypatch):
    text = (build.HERE / "README.md").read_text(encoding="utf-8")
    (tmp_path / "README.md").write_text(text + left, encoding="utf-8")
    monkeypatch.setattr(build, "HERE", tmp_path)
    with pytest.raises(ValueError, match="placeholders"):
        build.notebook(solved=False)


@pytest.mark.parametrize("solved", [False, True])
def test_the_code_cells_parse_and_use_what_you_wrote(solved):
    for week in build.WEEKS:
        code = [
            c.source
            for c in build.notebook(solved).cells
            if c.id.startswith(week) and c.cell_type == "code"
        ]
        for source in code:
            ast.parse(source)
        every = "\n".join(code)
        for _, name in (task for task in TASKS if task[0] == week):
            assert re.search(rf"\bcheck\w*\((?:\w+, )*{name}\b", every), f"nothing checks {name}"
            assert len(re.findall(rf"\b{name}\b", every)) >= 3, f"nothing uses {name}"


def names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """The names that a cell defines, and those that it uses."""
    made, used = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (used if isinstance(node.ctx, ast.Load) else made).add(node.id)
        elif isinstance(node, ast.FunctionDef):
            made.add(node.name)
        elif isinstance(node, ast.arg):
            made.add(node.arg)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            made |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    return made, used


def test_every_cell_finds_the_names_it_uses():
    """Also those in the annotations and inside the learner's functions."""
    known = set(dir(builtins))
    for cell in build.notebook(solved=True).cells:
        if cell.cell_type == "code":
            made, used = names(ast.parse(cell.source))
            assert not used - made - known, cell.id
            known |= made


@pytest.mark.parametrize("week", build.WEEKS)
def test_each_week_asks_before_it_tells(week):
    text = build.sections()[week]
    order = (
        "**Your move",
        "**Make a prediction first:**",
        "```bash",
        "![",
        "**Break it.**",
        "**Try it yourself.**",
    )
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert build.TOY not in text


def test_the_week_pages_and_an_old_link_still_fit_the_guide():
    guide = (build.HERE / "README.md").read_text(encoding="utf-8")
    pages = json.loads((build.HERE / "weeks.json").read_text(encoding="utf-8"))["weeks"]
    for week, page in pages.items():
        assert f"\n## {week} · {page['name']}\n" in guide
    # The table of all blocks links to a heading that W39 used to have. It leads to the exercise.
    anchor = '<a id="w39--check-which-decision-changed-and-which-report-mentioned-it"></a>\n\n'
    before, after = guide.split(anchor)
    assert after.startswith(build.TOY) and "(EXERCISE.md)" in after.split("\n## ")[0]
    assert "\n## W39 ·" in before and "w39--check" not in build.sections()["W39"]


def test_the_notebooks_leave_out_what_their_cells_show():
    """Each marker in the guide covers one figure, one table or the note on the bonus."""
    guide = "\n\n".join(build.sections().values())
    kept = "\n\n".join(
        c.source for c in build.notebook(solved=False).cells if c.cell_type == "markdown"
    )
    blocks = [part.split("</a>")[1].strip() for part in build.GUIDE_ONLY.findall(guide)]
    assert len(blocks) == guide.count("guide-only-") > 5
    assert all(block and block not in kept for block in blocks)
    assert all(block.startswith(("![", "| ", "After each week")) for block in blocks)
    assert "guide-only" not in kept and "python -m" not in kept and "figures/" not in kept
    assert "hf download" in kept  # the one command that has no cell


@pytest.mark.parametrize("week", build.WEEKS)
def test_the_figures_come_after_a_fold_opens(week):
    text = build.sections()[week]
    for picture in re.finditer(r"!\[", text):
        before = text[: picture.start()]
        assert before.count("<details>") == before.count("</details>") + 1


@pytest.mark.parametrize("solved", [False, True])
def test_the_next_question_keeps_the_best_push_hidden(solved):
    """The visible follow-up used to name the winner before the learner ran the cell."""
    week = cells("W38", solved)
    after = week["W38-after-cell-styles"]
    visible = re.sub(r"<details>.*?</details>", "", after, flags=re.DOTALL)
    assert "?" in visible
    assert "brief" not in visible and "brevity" not in visible and "5%" not in visible
    assert "against brief" in after and "5%" in after
