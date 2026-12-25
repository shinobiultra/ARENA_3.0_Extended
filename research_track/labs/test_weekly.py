"""Run the notebook downloads as standalone Python, including the small helper functions."""

import ast

import nbformat
import pytest

from research_track.course import WEEKS, load, practice
from research_track.labs.weekly import workbook


@pytest.fixture(scope="module")
def course():
    return load()


@pytest.mark.parametrize("week", WEEKS)
def test_week_offline_roundtrip(course, week):
    payload = workbook(course, week)
    assert payload == workbook(course, week)
    notebook = nbformat.reads(payload, as_version=4)
    nbformat.validate(notebook)
    case = practice(week)
    cells = {c.id: c.source for c in notebook.cells}
    assert case.prompt in cells["question"]
    assert case.solution not in cells["question"]
    assert case.transfer in cells["try"]
    assert case.solution in cells["check"]
    assert course.weeks[week]["investigation"] in cells["next"]
    assert list(cells).index("try") < list(cells).index("check")
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is None and not cell.outputs
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {"math", "itertools", "numpy.typing", "collections", "typing"}
            elif isinstance(node, ast.Import):
                assert all(alias.name == "numpy" for alias in node.names)
        exec(cell.source, namespace)
    assert namespace["before"] == case.measure(False)
    assert namespace["after"] == case.measure(True)
    assert namespace["differences"] == {
        name: value - namespace["before"][name] for name, value in namespace["after"].items()
    }
    assert len([c for c in course.weeks if c in cells["question"]]) == 1
