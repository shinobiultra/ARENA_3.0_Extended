"""Exercise stubs reach the learner as live code.

The build uncomments a ``# EXERCISE`` block only when every line in it starts with ``# `` or is empty
(``infrastructure/core/conversion/cell.py``). One bare ``#`` line leaves the whole block commented in the
exercises notebook, so the learner's next test call fails with a ``NameError``.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_IN_UPSTREAM_CHAPTERS = {"master_0_6.py", "master_0_7.py", "master_1_6.py"}


def _is_extension_master(path: Path) -> bool:
    """Chapters 5+ are the extension; chapters 0-4 are upstream ARENA apart from 0.6, 0.7 and 1.6."""
    chapter = int(path.relative_to(ROOT / "infrastructure" / "chapters").parts[0].removeprefix("chapter").split("_")[0])
    return chapter >= 5 or path.name in EXTENSION_IN_UPSTREAM_CHAPTERS


MASTERS = sorted(p for p in (ROOT / "infrastructure" / "chapters").rglob("master_*.py") if _is_extension_master(p))
COMMENTED_RAISE = re.compile(r"^\s*#\s*raise NotImplementedError", re.M)


def bare_comment_lines_in_exercise_blocks(text: str) -> list[int]:
    """Line numbers (1-based) of bare ``#`` lines inside ``# EXERCISE`` ... ``# END EXERCISE`` blocks."""
    bad, inside = [], False
    for number, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip()
        if stripped == "# EXERCISE":
            inside = True
        elif stripped == "# END EXERCISE":
            inside = False
        elif inside and stripped == "#":
            bad.append(number)
    return bad


def test_detector_flags_a_bare_comment_line():
    block = "# EXERCISE\n# def f(x):\n#     '''Doc.'''\n#\n#     raise NotImplementedError()\n# END EXERCISE\n"
    assert bare_comment_lines_in_exercise_blocks(block) == [4]
    assert bare_comment_lines_in_exercise_blocks(block.replace("\n#\n", "\n\n")) == []


@pytest.mark.parametrize("master", MASTERS, ids=lambda p: p.name)
def test_exercise_blocks_have_no_bare_comment_lines(master: Path):
    assert bare_comment_lines_in_exercise_blocks(master.read_text()) == []


EXERCISE_NOTEBOOKS = sorted(
    p
    for p in ROOT.glob("chapter*/exercises/*/*_exercises.ipynb")
    if int(p.parts[-4].removeprefix("chapter").split("_")[0]) >= 5 or p.name[:4] in {"0.6_", "0.7_", "1.6_"}
)


def test_there_are_extension_exercise_notebooks():
    assert len(EXERCISE_NOTEBOOKS) > 50


@pytest.mark.parametrize("notebook", EXERCISE_NOTEBOOKS, ids=lambda p: p.name[:40])
def test_exercise_notebook_has_no_commented_stub(notebook: Path):
    cells = json.loads(notebook.read_text())["cells"]
    commented = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and COMMENTED_RAISE.search("".join(c["source"]))]
    assert commented == []
