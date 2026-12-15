"""Held-out Quiz layout in every lesson master.

- The learner's answer cell holds only their answers; the key lives in a later cell, so it isn't on
  screen while they type their predictions.
- A quiz with interval questions says how edges are scored (``value >= edge`` goes to the higher interval).
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MASTERS = sorted(p for p in (ROOT / "infrastructure" / "chapters").rglob("master_*.py") if "my_answers = {" in p.read_text())
CELL = re.compile(r"# ! CELL TYPE: (\w+)\n(?:# ![^\n]*\n)*(.*?)(?=\n# ! CELL TYPE: |\Z)", re.S)
EDGE_RULE = "each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it"


def _cells(path: Path) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in CELL.finditer(path.read_text())]


def _answer_index(cells: list[tuple[str, str]]) -> int:
    return next(i for i, (kind, body) in enumerate(cells) if kind == "code" and "my_answers = {" in body)


def test_there_are_quiz_masters():
    assert len(MASTERS) > 50


@pytest.mark.parametrize("master", MASTERS, ids=lambda p: p.stem)
def test_key_is_not_in_the_answer_cell(master):
    cells = _cells(master)
    i = _answer_index(cells)
    answer = cells[i][1]
    assert "Quiz(" not in answer and ".score(" not in answer, "move the key and the scoring call into their own cell after the answers"
    assert any(kind == "code" and "Quiz(" in body for kind, body in cells[i + 1 :]), "the key cell should follow the answer cell"


@pytest.mark.parametrize("master", [m for m in MASTERS if "Interval(" in m.read_text()], ids=lambda p: p.stem)
def test_interval_quizzes_state_the_edge_rule_before_the_answers(master):
    cells = _cells(master)
    kind, body = cells[_answer_index(cells) - 1]
    assert kind == "markdown" and EDGE_RULE in " ".join(body.split())
