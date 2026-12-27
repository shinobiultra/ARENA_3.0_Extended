"""Exercise the shipped pairs without starting training on a reader-only install."""

import ast
import io
import json
import re
from collections import Counter
from posixpath import dirname, join, normpath
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import nbformat
import pytest

from infrastructure.extension import route
from infrastructure.extension.learner.quiz import Interval, Quiz
from mastery_hub import alchemy
from scripts import build_alchemy as build


@pytest.mark.parametrize("unit", alchemy.QUESTIONS)
def test_shipped_notebooks_match_master_and_recover_all_definitions(unit):
    build.build(unit)
    book = build.source_book(unit, "solutions")
    answers = [
        i
        for i, c in enumerate(book.cells)
        if c.cell_type == "code" and re.search(r"(?m)^my_answers\s*=", c.source)
    ]
    (i,) = answers
    assignments = ast.parse(book.cells[i].source).body
    assert [ast.unparse(s.targets[0]) for s in assignments] == ["my_answers", "my_reasons"]
    assert all(
        len(ast.literal_eval(s.value)) == 5 and not any(ast.literal_eval(s.value).values())
        for s in assignments
    )
    scoring = ast.parse(book.cells[i + 2].source)
    keys = Counter()
    for c in ast.walk(scoring):
        if isinstance(c, ast.Call) and ast.unparse(c.func) == "Interval":
            points = (
                c.args[1]
                if len(c.args) > 1
                else next(kw.value for kw in c.keywords if kw.arg == "points")
            )
            keys[ast.literal_eval(c.args[0])] += ast.literal_eval(points)
    assert set(keys) == set("abcde")
    assert max(keys.values()) <= 0.35 * sum(keys.values())
    bonus = next(j for j, c in enumerate(book.cells) if c.source.startswith("## ☆ Bonus"))
    assert book.cells[bonus - 1].cell_type == "code"
    assert any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(book.cells[bonus - 1].source)))


@pytest.mark.parametrize("unit", alchemy.QUESTIONS)
def test_collapsed_quiz_reveals_hide_the_answer_letters(unit):
    answer_suffix = re.compile(r"(?:[·—:=]|\()\s*[a-e]\s*\)?\s*$", re.IGNORECASE)
    for kind in build.KINDS:
        book = build.source_book(unit, kind)
        in_quiz = False
        for cell in book.cells:
            if cell.cell_type != "markdown":
                continue
            if cell.source == build.QUIZ:
                in_quiz = True
            elif cell.source.startswith("## ☆ Bonus"):
                break
            if in_quiz:
                titles = re.findall(r"<summary>(.*?)</summary>", cell.source, re.DOTALL)
                for title in titles:
                    if "reveal" in title.lower():
                        assert not answer_suffix.search(title), (unit, kind, title)


def test_stability_key_check_rejects_swapped_scorer_letters():
    """Replay the interval check on the five saved measurements, without fitting the RNNs."""
    book = build.source_book("u04", "solutions")
    score = next(c.source for c in book.cells if "quiz.score(my_answers)" in c.source)
    bonus = next(i for i, c in enumerate(book.cells) if c.source.startswith("## ☆ Bonus"))
    measured = book.cells[bonus - 1].source
    check = measured[measured.index("edges = ") :]

    saved = nbformat.read(build.UNITS["u04"] / "training/solutions.ipynb", as_version=4)
    output = "".join(o.text for o in saved.cells[bonus - 1].outputs if o.output_type == "stream")
    values = [float(v) for v in re.findall(r"(?m)^Q[1-5] +([0-9.e+-]+) +interval", output)]
    assert len(values) == 5
    scope: dict[str, object] = {
        "Interval": Interval,
        "Quiz": Quiz,
        "my_answers": {},
        "values": values,
    }

    def run_cell(source):
        exec(source, scope)  # noqa: S102 - only code built from the local Python master

    run_cell(score)
    run_cell(check)
    quiz = scope["quiz"]
    assert isinstance(quiz, Quiz)
    q = quiz.questions
    q["Q1"], q["Q2"] = q["Q2"], q["Q1"]
    with pytest.raises(AssertionError):
        run_cell(check)


def test_portable_download_contains_only_notebooks_and_quiz_scorer():
    study = route.load_cached(build.ROOT)
    payload = alchemy.pack(study, build.ROOT, alchemy.QUESTIONS)
    assert payload == alchemy.pack(study, build.ROOT, alchemy.QUESTIONS)
    with ZipFile(io.BytesIO(payload)) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {alchemy.SCORER} | {
            (folder / "training" / f"{kind}.ipynb").relative_to(build.ROOT).as_posix()
            for folder in build.UNITS.values()
            for kind in build.KINDS
        }
        for f in z.namelist():
            assert z.read(f) == (build.ROOT / f).read_bytes()
            if f.endswith(".ipynb"):
                for cell in json.loads(z.read(f))["cells"]:
                    if cell["cell_type"] != "markdown":
                        continue
                    for href in re.findall(r"\]\(([^\s)]+)", "".join(cell["source"])):
                        target = urlsplit(href)
                        if not target.scheme and not target.netloc and target.path:
                            assert (
                                normpath(join(dirname(f), unquote(target.path))) in z.namelist()
                            ), (
                                f,
                                href,
                            )


def test_drifted_public_solution_fails_even_if_reference_still_runs():
    draft = build.source_book("u01", "exercises")
    worked = build.source_book("u01", "solutions")
    cell = next(c for c in draft.cells if build.SOLUTION.search(c.source))
    cell.source = build.SOLUTION.sub(
        "<summary>Solution</summary>\n```python\npass\n```", cell.source
    )
    with pytest.raises(ValueError, match="differ"):
        build.complete(draft, worked)


@pytest.mark.parametrize("unit", [*alchemy.QUESTIONS, "../u01", "u08", ["u01", "u07"]])
def test_read_only_unit_routing(unit):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(build.HUB / "read.py"), default_timeout=30)
    app.query_params["alchemy"] = unit
    app.run()
    assert not app.exception
    if isinstance(unit, str) and unit in alchemy.QUESTIONS:
        assert app.header[0].value == alchemy.QUESTIONS[unit]
        assert len(app.get("download_button")) == 2
    else:
        assert app.info and not app.get("download_button")
